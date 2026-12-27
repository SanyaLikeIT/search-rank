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


def export_job(root: Path, kind: str, part: str, limit: int) -> Path:
    import pyarrow as pa

    from .engine import Engine
    from .train import groups

    job = root / "jobs" / (kind + ".parquet")
    catalog = read(root / "manifest.json")["catalog"]
    binding = {"catalog": catalog, "kind": kind, "model": CFG[kind]}
    with atomic(job) as tmp:
        if kind == "dense":
            from shutil import copyfile

            if checksum(root / "products.parquet") != catalog:
                raise ValueError("Catalog mismatch")
            copyfile(root / "products.parquet", tmp)
        else:
            engine = Engine(root)
            binding.update(part=part, engine=engine.key)
            rows = []
            for g in groups(root, part)[:limit]:
                for r in engine.search(g.query, 20, "ranker")["results"]:
                    rows.append(dict(qid=g.qid, query=g.query, **engine.product(r["product_id"])))
            if not rows:
                raise ValueError("No cascade candidates")
            pq.write_table(pa.Table.from_pylist(rows), tmp)
    save(job.with_suffix(".json"), dict(binding, sha256=checksum(job)))
    return job


def import_results(root: Path, kind: str, out: Path) -> dict:
    from .engine import Engine

    job = root / "jobs" / (kind + ".parquet")
    meta = read(job.with_suffix(".json"))
    manifest = read(root / "manifest.json")
    if (
        meta["kind"] != kind
        or meta["catalog"] != manifest["catalog"]
        or meta["model"] != CFG[kind]
        or checksum(job) != meta["sha256"]
    ):
        raise ValueError("Stale job")
    if kind == "cross" and meta["engine"] != Engine(root).key:
        raise ValueError("Ranker changed after export")
    if kind == "dense" and checksum(job) != manifest["catalog"]:
        raise ValueError("Wrong document order")
    folder = root / "imported"
    target = folder / (digest([meta, read(out / "export.json")]) + ".npy")
    shape = (
        (manifest["count"], 384) if kind == "dense" else (pq.ParquetFile(job).metadata.num_rows,)
    )
    with atomic(target) as tmp:
        matrix = np.lib.format.open_memmap(tmp, mode="w+", dtype="f", shape=shape)
        n = 0
        for keys, values in verified(job, out, kind):
            if kind == "dense" and not np.allclose(np.linalg.norm(values, axis=1), 1, atol=1e-4):
                raise ValueError("Expected normalized vectors")
            matrix[n : n + len(keys)] = values
            n += len(keys)
        if n != shape[0]:
            raise ValueError("Incomplete import")
        matrix.flush()
        del matrix
    active = dict(meta, file=target.name, values_sha=checksum(target), rows=n)
    save(folder / (kind + ".json"), active)
    return active


def imported(root: Path, kind: str, catalog: str):
    folder = root / "imported"
    stamp = folder / (kind + ".json")
    if not stamp.exists():
        return None, None
    meta = read(stamp)
    path = folder / meta["file"]
    if (
        path.parent != folder
        or meta["catalog"] != catalog
        or meta["model"] != CFG[kind]
        or checksum(path) != meta["values_sha"]
    ):
        raise ValueError("Incompatible imported scores")
    values = np.load(path, mmap_mode="r")
    if kind == "dense":
        if meta["sha256"] != catalog or values.shape != (meta["rows"], 384):
            raise ValueError("Incompatible embedding matrix")
        return meta, values
    job = root / "jobs/cross.parquet"
    if checksum(job) != meta["sha256"]:
        raise ValueError("Cross job changed")
    rows = pq.read_table(job, columns=["query", "pid"]).to_pylist()
    return meta, {(r["query"], r["pid"]): float(v) for r, v in zip(rows, values, strict=True)}
