import math
from collections import Counter

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from sklearn.metrics import ndcg_score

from searchrank.common import read
from searchrank.data import inspect_file, partition, prepare
from searchrank.download import PREFIX
from searchrank.fixture import fixture
from searchrank.lexical import Index
from searchrank.metrics import GAIN, aggregate, bootstrap, judged, retrieval
from searchrank.text import clean, normalize, tokens


def test_split():
    rows = [
        ("1", "Blue pen!", "train"),
        ("2", "BLUE PEN", "test"),
        ("3", "chair", "train"),
        ("4", "Chair", "train"),
    ]
    result, overlap = partition(rows, "full")
    assert result[0]["part"] == "quarantine" and result[1]["part"] == "test"
    assert result[2]["part"] == result[3]["part"]
    assert overlap == ["blue pen"]
    assert partition(rows[::-1], "full")[0] == result


def test_shuffled_join(tmp_path):
    fixture(tmp_path)
    root = tmp_path / "local"
    first = prepare(tmp_path, root, "local")
    assert first["count"] == 80
    assert pq.read_table(root / "products.parquet").to_pylist()[0]["title"] == "Nova X100 camera"
    assert pq.read_table(root / "qrels.parquet").to_pylist()[0] == dict(id=0, qid="0", grade="E")
    assert read(root / "manifest.json")["stats"]["unmatched"] == 0
    assert prepare(tmp_path, root, "local")["key"] == first["key"]
    path = tmp_path / (PREFIX + "products.parquet")
    table = pq.read_table(path)
    pq.write_table(pa.concat_tables([table, table.slice(0, 1)]), path)
    with pytest.raises(ValueError, match="duplicate_product_keys"):
        prepare(tmp_path, root, "local")


@pytest.mark.parametrize("text", ["<HTML>", "version https://git-lfs.github.com/spec/v1"])
def test_bad_files(tmp_path, text):
    path = tmp_path / "data.parquet"
    path.write_text(text)
    with pytest.raises(ValueError):
        inspect_file(path)


def test_text():
    assert clean("a<script>bad</script><b>pen</b> &amp; paper") == "a pen & paper"
    assert normalize(" ＴＶ, X100 USB-C 2.5kg!") == "tv x100 usb-c 2.5kg"


def test_postings_vs_scan(tmp_path):
    texts = ["red red bag", "blue bag", "red", ""]
    index = Index.build([dict(title=t, brand="", color="", bullet="") for t in texts])
    bm, cos, details = index.score("red", explain=True)
    assert bm[0] == pytest.approx(math.log(2) * 2 * 2.2 / (2 + 1.2 * (0.25 + 0.75 * 3 / 1.5)))
    assert cos[2] == pytest.approx(1) and cos[3] == 0
    assert details[0]["df"] == 2
    assert index.postings("red")[0].tolist() == [0, 2]
    bm, cos, _ = index.score("red bag")
    expected = []
    for text in texts:
        counts = Counter(tokens(text))
        expected.append(
            sum(
                math.log(2)
                * counts[t]
                * 2.2
                / (counts[t] + 1.2 * (0.25 + 0.75 * len(tokens(text)) / 1.5))
                for t in ["red", "bag"]
            )
        )
    np.testing.assert_allclose(bm, expected)
    np.testing.assert_allclose(
        cos,
        [
            3 / math.sqrt(10),
            1 / math.sqrt(2 * (1 + ((1 + math.log(5 / 2)) / (1 + math.log(5 / 3))) ** 2)),
            1 / math.sqrt(2),
            0,
        ],
    )
    ids = np.array([3, 1, 0])
    np.testing.assert_allclose(index.score("red bag", ids)[0], bm[ids])
    assert not index.score("qzx")[0].any()
    assert "X99" not in index.suggest("X99")
    index.persist(tmp_path, {"catalog": "one"})
    np.testing.assert_allclose(Index.load(tmp_path, {"catalog": "one"}).score("red bag")[0], bm)
    with pytest.raises(ValueError, match="Stale"):
        Index.load(tmp_path, {"catalog": "two"})


def test_direct_gain_and_empty():
    labels = {0: "E", 1: "S", 2: "C", 3: "I"}
    perfect = judged([0, 1, 2, 3], labels)
    assert perfect["ndcg10"] == 1 and perfect["precision10"] == 0.1
    rev = judged([3, 2, 1, 0], labels)
    assert rev["mrr10"] == 0.25
    assert rev["ndcg10"] == pytest.approx(
        ndcg_score([[GAIN[x] for x in labels.values()]], [[1, 2, 3, 4]], k=10)
    )
    assert judged([1, 0], {0: "E", 1: "I"})["ndcg10"] == pytest.approx(1 / math.log2(3))
    zero = judged([1], {1: "I"})
    assert zero["ndcg10"] is None and zero["no_exact"] == 1
    assert aggregate([zero, perfect])["ndcg10"] == 1
    assert bootstrap([0.2, 0.2])["ci95"] == [0.2, 0.2]
    with pytest.raises(ValueError):
        judged([0], labels)


def test_retrieval_unknown_and_omission():
    labels = {1: "E", 2: "S"}
    for order in [[2, 3], [3, 2]]:
        result = retrieval(order, labels, [2, 3])
        assert result["known_recall100"] == 0 and result["union_coverage"] == 0
        assert result["unjudged10"] == 0.5 and result["union_oracle_ndcg10"] < 1
    assert retrieval([], {2: "C"}, [])["known_recall10"] is None


def test_third_party_shard_contract(tmp_path):
    from searchrank.common import CFG, checksum, save

    files = {}
    for part, n in [("train", 11), ("test", 4)]:
        for i in range(n):
            name = f"{part}-{i}.parquet"
            row = dict(
                query_id=part + str(i),
                query=part + " query " + str(i),
                product_id="shared",
                product_locale="us",
                small_version=1,
                esci_label="Substitute",
                product_title="same item",
                product_brand="",
                product_color="",
                product_bullet_point="",
            )
            pq.write_table(pa.Table.from_pylist([row]), tmp_path / name)
            files[name] = checksum(tmp_path / name)
    save(tmp_path / "shards.json", dict(revision=CFG["tasksource"], files=files))
    result = prepare(tmp_path, tmp_path / "output", "local", "tasksource")
    assert result["count"] == 1
    assert result["stats"]["before"] == {"train": [11, 11], "test": [4, 4]}
    assert result["stats"]["labels"] == {"S": 15}
    assert result["stats"]["selected"]["test"] == 4
    (tmp_path / "test-1.parquet").write_bytes((tmp_path / "train-1.parquet").read_bytes())
    with pytest.raises(ValueError, match="shard mismatch"):
        prepare(tmp_path, tmp_path / "output", "local", "tasksource")
