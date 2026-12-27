import numpy as np
import pytest

from searchrank.benchmark import orders
from searchrank.common import read, save
from searchrank.engine import Engine
from searchrank.exchange import export, export_job, import_results, imported
from searchrank.metrics import judged
from searchrank.options import Options, contiguous, transform
from searchrank.verify import verify


@pytest.fixture(scope="module")
def prepared(tmp_path_factory):
    from searchrank.benchmark import benchmark
    from searchrank.data import prepare
    from searchrank.engine import build
    from searchrank.train import train

    root = tmp_path_factory.mktemp("offline")
    prepare(root, root, "fixture")
    build(root)
    train(root)
    benchmark(root, samples=2)
    return root


@pytest.fixture
def root(prepared, tmp_path):
    import shutil

    return shutil.copytree(prepared, tmp_path / "copy")


def test_evidence(root):
    assert verify(root)["numeric"] == "verified"
    path = root / "runs" / read(root / "latest.json")["run"] / "metrics.json"
    original = read(path)
    for key in ["source", "code", "catalog", "split_hash", "fingerprint"]:
        save(path, {**original, key: "bad"})
        with pytest.raises(ValueError):
            verify(root)
    save(path, {**original, "wins": 900})
    with pytest.raises(ValueError, match="Bootstrap"):
        verify(root)
    save(path, original)
    save(path.parent / "paired.json", [[0, 1]])
    with pytest.raises(ValueError):
        verify(root)
    assert "not verified" in verify(root / "absent")["report"]
    (root / "ranker.txt").write_text("bad")
    with pytest.raises(ValueError):
        Engine(root)


def test_retraining(root):
    from searchrank.train import train

    key = Engine(root).key
    train(root)
    assert Engine(root).key == key


class MockEncoder:
    kind = "dense"

    def encode(self, texts):
        v = np.zeros((len(texts), 384), dtype="f")
        v[:, 0] = 1
        return v


def test_full_import_and_rollback(root):
    job = export_job(root, "dense", "dev", 4)
    out = root / "bundle"
    export(job, out, "dense", MockEncoder(), 15)
    previous = import_results(root, "dense", out)
    path = out / "export.json"
    stamp = read(path)
    save(path, {**stamp, "files": stamp["files"][:-1]})
    with pytest.raises(ValueError):
        import_results(root, "dense", out)
    assert imported(root, "dense", previous["catalog"])[0] == previous


def test_catalog_parity_and_no_labels(root):
    from searchrank.lexical import Index

    engine = Engine(root)
    engine.items += [
        dict(id=i, pid=f"Z{i:03}", brand="", color="", title="fixed phrase", bullet="")
        for i in range(80, 240)
    ]
    engine.index = Index.build(engine.items)
    engine.encoder = MockEncoder()
    engine.matrix = MockEncoder().encode(engine.items)
    engine.methods += ["dense", "fusion", "cascade", "adaptive"]
    engine.router = dict(coef=[0.0] * 4, bias=0.4)

    class Cross:
        def encode(self, pairs):
            return np.arange(len(pairs), dtype="f")

    engine.cross = Cross()
    (root / "qrels.parquet").unlink()
    for query in ("fixed phrase", "qzxunknown", "nova x100"):
        pool = engine.pool(query)
        rankings = orders(engine, pool, True, query)
        rankings["cascade"] = engine.rerank(query, rankings["ranker"])[0]
        for method, order in rankings.items():
            actual = engine.search(query, 100, method)["results"]
            assert [r["product_id"] for r in actual] == [
                engine.items[i]["pid"] for i in order[:100]
            ]
    assert len(engine.search("fixed phrase", 100, "phrase")["results"]) == 100
    assert not engine.search("qzxunknown", 100, "phrase")["results"]


def test_filters_and_switches(root):
    e = Engine(root)
    assert contiguous(["nova", "x100", "ii"], ["nova", "x100"])
    assert not contiguous(["nova", "green", "x100"], ["nova", "x100"])
    assert transform("piñata", True, False) == "pinata"
    assert all(
        r["product_id"].startswith("F00")
        for r in e.search("Nova X100", options=Options(brand="nova", positional=True))["results"]
    )
    assert e.search("red", options=Options(color="red"))["results"]
    assert not e.search("red", options=Options(color="pink"))["results"]
    assert not e.search("X100", options=Options(brand="blue"))["results"]
    assert "65w" not in e.index.suggest("65W")
    assert e.search("USB-C 65W", options=Options(stemming=True))["results"]
    assert e.search("headphnes", options=Options(suggestions=False))["suggestions"] == {}
    assert judged([0, 1, 2], {0: "E", 1: "C", 2: "E"})["map10"] == pytest.approx((1 + 2 / 3) / 2)
    assert judged([1], {1: "I"})["hit10"] == 0


def test_corrupt_ann_and_changed_catalog(root):
    from searchrank.backends import Neighbors, build_ann
    from searchrank.dense import vector_key

    engine = Engine(root)
    engine.matrix = MockEncoder().encode(engine.items)
    ready = root / "vectors" / vector_key(engine.meta) / "ready.json"
    save(ready, {"sha256": "fixture"})
    build_ann(engine, "flat")
    index = Neighbors(root, engine.meta, "flat", 384)
    assert len(index.select(engine.matrix[0], 10)) == 10
    save(ready, {"sha256": "changed"})
    with pytest.raises(ValueError, match="Incompatible"):
        Neighbors(root, engine.meta, "flat", 384)
    save(ready, {"sha256": "fixture"})
    (root / "ann/flat-384/index.faiss").write_bytes(b"bad")
    with pytest.raises(ValueError, match="Incompatible"):
        Neighbors(root, engine.meta, "flat", 384)


def test_api_events_cache_and_outage(root, monkeypatch):
    from fastapi.testclient import TestClient

    from searchrank import api

    received = []
    memory = {}

    class Store:
        client = True

        def access(self, key, value=None):
            if value is not None:
                memory[key] = value.copy()
            return memory.get(key)

    monkeypatch.setattr(api, "Cache", lambda url: Store())
    monkeypatch.setattr(api, "deliver", received.extend)
    monkeypatch.setenv("SEARCHRANK_EVENTS", "1")
    monkeypatch.delenv("SEARCHRANK_PG", raising=False)
    monkeypatch.delenv("SEARCHRANK_ELASTIC", raising=False)
    with TestClient(api.create_app(Engine(root))) as client:
        q = {"query": "Nova X100", "user_id": "00000000-0000-0000-0000-000000000001"}
        first, second = [client.post("/search", json=q).json() for _ in range(2)]
        assert (first["cache"], second["cache"]) == ("miss", "hit")
        assert first["event_context"]["request_id"] != second["event_context"]["request_id"]
        assert all("event_context" not in value for value in memory.values())
        event = {
            **first["event_context"],
            "position": 1,
            "product_id": first["results"][0]["product_id"],
        }
        for action in ("click", "add_to_cart", "purchase"):
            assert client.post("/events", json={**event, "action": action}).is_success
        assert {e.action for e in received} == {
            "search",
            "impression",
            "click",
            "add_to_cart",
            "purchase",
        }
        assert all(q["query"] not in e.model_dump_json() for e in received)
        assert (
            client.post("/events", json={**event, "action": "click", "simulated": True}).status_code
            == 422
        )
        assert client.post("/search", json={**q, "method": "elastic"}).status_code == 503
