"""Portable inference shards for explicitly prepared, ID-keyed Parquet jobs."""

from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from .common import CFG, atomic, checksum, digest, read, save
from .dense import Encoder
from .text import document


def batches(job: Path, kind: str, size: int):
    if kind not in {"dense", "cross"}:
        raise ValueError("Expected dense or cross")
    seen = set()
    for batch in pq.ParquetFile(job).iter_batches(batch_size=size):
        rows = batch.to_pylist()
        keys = [(r["qid"], r["pid"]) if kind == "cross" else (r["pid"],) for r in rows]
        if (
            len(set(keys)) != len(keys)
            or seen.intersection(keys)
            or any(None in key for key in keys)
        ):
            raise ValueError("Duplicate or null job key")
        seen.update(keys)
        yield rows, keys


def export(job: Path, out: Path, kind: str, encoder: Encoder, size: int = 512) -> None:
    if encoder.kind != kind:
        raise ValueError("Wrong encoder")
    identity = digest([checksum(job), CFG[kind], size])
    files = []
    for i, (rows, keys) in enumerate(batches(job, kind, size)):
        target = out / f"{identity}-{i}.npz"
        stamp = target.with_suffix(".json")
        if not (stamp.exists() and target.exists() and read(stamp)["sha256"] == checksum(target)):
            data = [(r["query"], document(r)) if kind == "cross" else document(r) for r in rows]
            with atomic(target) as tmp, tmp.open("wb") as file:
                np.savez(file, keys=np.asarray(keys, dtype=str), scores=encoder.encode(data))
            save(stamp, dict(sha256=checksum(target)))
        files.append(checksum(target))
    save(out / "export.json", dict(key=identity, kind=kind, size=size, files=files))


def verified(job: Path, out: Path, kind: str):
    meta = read(out / "export.json")
    key = digest([checksum(job), CFG[kind], meta["size"]])
    if meta["key"] != key or meta["kind"] != kind:
        raise ValueError("Job or model mismatch")
    chunks = batches(job, kind, meta["size"])
    for i, ((_, expected), sha) in enumerate(zip(chunks, meta["files"], strict=True)):
        file = out / f"{key}-{i}.npz"
        if checksum(file) != sha:
            raise ValueError("Shard checksum mismatch")
        with np.load(file, allow_pickle=False) as shard:
            values = shard["scores"]
            shape = (len(expected), 384) if kind == "dense" else (len(expected),)
            if (
                not np.array_equal(shard["keys"], np.asarray(expected, dtype=str))
                or values.shape != shape
                or not np.isfinite(values).all()
            ):
                raise ValueError("Shard alignment mismatch")
            yield expected, values
