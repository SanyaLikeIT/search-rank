import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from searchrank.exchange import export, verified


@pytest.mark.parametrize("kind", ["dense", "cross"])
def test_return_alignment_and_checksum(tmp_path, kind):
    class Stub:
        def encode(self, texts):
            return np.zeros((len(texts), 384) if kind == "dense" else len(texts), dtype="f")

    model = Stub()
    model.kind = kind
    job = tmp_path / "job.parquet"
    rows = [
        dict(qid="Q1", pid=str(i), query="lamp", title="lamp", brand="", color="", bullet="")
        for i in range(3)
    ]
    pq.write_table(pa.Table.from_pylist(rows), job)
    export(job, tmp_path, kind, model, 2)
    assert sum(len(k) for k, _ in verified(job, tmp_path, kind)) == 3
    next(tmp_path.glob("*.npz")).write_bytes(b"bad")
    with pytest.raises(ValueError, match="checksum"):
        list(verified(job, tmp_path, kind))
    pq.write_table(pa.Table.from_pylist(rows[::-1]), job)
    with pytest.raises(ValueError, match="Job"):
        list(verified(job, tmp_path, kind))
