import json
from pathlib import Path

import faiss
import numpy as np
import pytest
from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

from searchrank.__main__ import main
from searchrank.ann import index_for, overlap
from searchrank.api import create_app
from searchrank.common import ROOT, read
from searchrank.dense import unit
from searchrank.engine import Engine, cascade
from searchrank.features import fusion, rank, rrf
from searchrank.train import groups, matrix


@pytest.fixture
def lab(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    main(["smoke"])
    return Path("artifacts/fixture")


def test_fusion_ties_and_cascade():
    assert rrf([[1, 2], [2, 3]]) == {1: 1 / 61, 2: 1 / 62 + 1 / 61, 3: 1 / 62}
    assert rank(np.array([2, 1, 3]), np.array([0.5, 0.5, 0.5]), 2) == [1, 2]
    np.testing.assert_allclose(fusion(np.ones(2), np.array([0.3, 0.8]), 0.25), [0, 0.75])
    assert cascade(list(range(25)), np.arange(20)) == list(range(19, -1, -1)) + list(range(20, 25))


def test_vectors_and_ann():
    rows = unit(np.array([[0, 0], [1, 2], [1, 0]]))
    assert np.isfinite(rows).all() and not rows[0].any()
    assert rows.dtype == np.float32
    for m in (0, 16):
        model = index_for(2, m)
        assert model.metric_type == faiss.METRIC_INNER_PRODUCT
        model.add(rows)
        _, ids = model.search(rows[1:], 2)
        assert ids[:, 0].tolist() == [1, 2]
        assert overlap(ids, ids) == 1


def test_cli_api_parity(lab, capsys):
    client = TestClient(create_app(Engine(lab)))
    capsys.readouterr()
    main(["search", "--profile", "fixture", "--query", "Nova X100", "--method", "ranker"])
    expected = json.loads(capsys.readouterr().out)
    assert client.get("/health").json()["products"] == 80
    result = client.post("/search", json={"query": "Nova X100", "method": "ranker"}).json()
    assert result["results"] == expected["results"]
    pid = result["results"][0]["product_id"]
    assert client.get("/products/" + pid).json()["pid"] == pid
    explanation = client.post("/explain", json={"query": "Nova X100", "product_id": pid}).json()
    assert sum(explanation["ranker_contributions"].values()) == pytest.approx(
        result["results"][0]["score"]
    )
    assert client.get("/products/missing").status_code == 404
    assert client.post("/search", json={"query": "nova", "method": "dense"}).status_code == 503
    for body in [
        {"query": " "},
        {"query": "?"},
        {"query": "a", "k": 101},
        {"query": "a", "method": "oracle"},
    ]:
        assert client.post("/search", json=body).status_code == 422


def test_inference_without_labels_and_alignment(lab):
    engine = Engine(lab)
    dev = groups(lab, "dev")
    pools = [engine.pool(g.query, g.ids) for g in dev]
    pools[0].ids = pools[0].ids[::-1]
    with pytest.raises(ValueError, match="Misaligned"):
        matrix(dev, pools)
    for name in ("qrels", "queries", "splits"):
        (lab / (name + ".parquet")).rename(lab / (name + ".hidden"))
    again = Engine(lab)
    assert (
        again.search("nova", method="ranker")["results"]
        == engine.search("nova", method="ranker")["results"]
    )
    assert again.search("qzxunknown")["results"] == []
    with pytest.raises(ValueError):
        again.search("")


def test_report(lab):
    report = read(lab / "runs" / read(lab / "latest.json")["run"] / "metrics.json")
    assert report["judged"]["bm25"]["zero_idcg"] == 1
    assert report["paired"]["n"] == 4
    assert report["retrieval"]["ranker"]["no_exact"] == 1
    assert report["cascade_judged"] == {}


def test_streamlit(lab, monkeypatch):
    monkeypatch.setenv("SEARCHRANK_PROFILE", "fixture")
    app = AppTest.from_file(str(ROOT / "app/lab.py"), default_timeout=15).run()
    assert not app.exception
    assert [t.label for t in app.tabs] == ["Search", "Compare", "Inspect", "Benchmark"]
    app.button[1].click().run()
    assert app.text_input[0].value == "red headphones"
    app.selectbox[0].select("ranker").run()
    next(b for b in app.button if b.label == "Compare rankings").click().run()
    assert not app.exception
    next(b for b in app.button if b.label == "Explain score").click().run()
    assert not app.exception
    app.text_input[0].input("").run()
    assert app.warning


def test_changed_params_invalidate_latest(lab):
    from searchrank.common import save

    decision = read(lab / "decision.json")
    decision["params"]["b"] = 0.01
    save(lab / "decision.json", decision)
    assert read(lab / "latest.json")["key"] != Engine(lab).key
