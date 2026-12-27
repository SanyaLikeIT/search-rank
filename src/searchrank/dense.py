"""Pinned ONNX inference. Documents always use ascending dense ID order on disk."""

import time
from pathlib import Path

import numpy as np
import psutil
import pyarrow.parquet as pq

from .common import CFG, atomic, checksum, digest, read, revision, save
from .text import document


def unit(x: np.ndarray) -> np.ndarray:
    x = np.ascontiguousarray(x, dtype=np.float32)
    norm = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.where(norm == 0, 1, norm)


class Encoder:
    def __init__(self, kind: str = "dense", models: Path = Path("models")):
        import onnxruntime as ort
        from tokenizers import Padding, Tokenizer, Truncation

        cfg = CFG[kind]
        root = models / cfg["revision"]
        for file, key in [("model.onnx", "sha256"), ("tokenizer.json", "tokenizer_sha256")]:
            if checksum(root / file) != cfg[key]:
                raise ValueError(f"{kind} {file} checksum mismatch")
        self.tokenizer = Tokenizer.from_file(str(root / "tokenizer.json")).compile()
        self.pad = Padding()
        self.truncate = Truncation(cfg["limit"])
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        self.model = ort.InferenceSession(
            str(root / "model.onnx"), options, providers=["CPUExecutionProvider"]
        )
        self.kind = kind

    def encode(self, texts: list, batch: int = 16) -> np.ndarray:
        result = []
        offset = 0
        while offset < len(texts):
            if psutil.virtual_memory().available < 1024**3:
                batch = min(4, batch)
            chunk = texts[offset : offset + batch]
            encoded = self.tokenizer.encode_batch(chunk, padding=self.pad, truncation=self.truncate)
            inputs = {
                k: np.asarray([getattr(e, v) for e in encoded], dtype=np.int64)
                for k, v in [
                    ("input_ids", "ids"),
                    ("attention_mask", "attention_mask"),
                    ("token_type_ids", "type_ids"),
                ]
            }
            try:
                output = self.model.run(None, inputs)[0]
            except MemoryError:
                if batch <= 1:
                    raise
                batch //= 2
                continue
            if self.kind == "dense":
                mask = inputs["attention_mask"][:, :, None].astype("f")
                result.append(unit((output * mask).sum(axis=1) / mask.sum(axis=1)))
            else:
                result.append(output.reshape(-1))
            offset += len(chunk)
        return np.concatenate(result)


def vector_key(manifest: dict) -> str:
    return digest([manifest["catalog"], CFG["dense"], revision("dense", "text")])


def build_vectors(root: Path, encoder: Encoder, shard_size: int = 512) -> None:
    manifest = read(root / "manifest.json")
    key = vector_key(manifest)
    folder = root / "vectors" / key
    target = folder / "catalog.npy"
    if (
        target.exists()
        and (folder / "ready.json").exists()
        and checksum(target) == read(folder / "ready.json")["sha256"]
    ):
        return
    if checksum(root / "products.parquet") != manifest["catalog"]:
        raise ValueError("Catalog changed")
    size = manifest["count"]
    print(f"Float32 matrix estimate {size * 384 * 4 / 2**20:.1f} MiB + checkpoints", flush=True)
    start = time.monotonic()
    with atomic(target) as tmp:
        matrix = np.lib.format.open_memmap(tmp, mode="w+", dtype="f", shape=(size, 384))
        offset = 0
        for batch in pq.ParquetFile(root / "products.parquet").iter_batches(shard_size):
            items = batch.to_pylist()
            stop = offset + len(items)
            if [r["id"] for r in items] != list(range(offset, stop)):
                raise ValueError("Misaligned product IDs")
            shard = folder / f"part-{offset}-{stop}.npy"
            stamp = shard.with_suffix(".json")
            if not (shard.exists() and stamp.exists() and read(stamp)["sha256"] == checksum(shard)):
                docs = [document(p) for p in items]
                order = np.argsort([len(d) for d in docs])
                values = encoder.encode([docs[i] for i in order])[np.argsort(order)]
                with atomic(shard) as part, part.open("wb") as file:
                    np.save(file, values)
                save(stamp, dict(sha256=checksum(shard)))
            matrix[offset:stop] = np.load(shard, allow_pickle=False)
            offset = stop
            print(f"{stop}/{size} products, {time.monotonic() - start:.1f}s", flush=True)
        if offset != size:
            raise ValueError("Unexpected product count")
        matrix.flush()
        del matrix
    save(folder / "ready.json", dict(sha256=checksum(target), key=key))


def vectors(root: Path, manifest: dict) -> np.ndarray:
    key = vector_key(manifest)
    folder = root / "vectors" / key
    info = read(folder / "ready.json")
    path = folder / "catalog.npy"
    if info["key"] != key or checksum(path) != info["sha256"]:
        raise ValueError("Mismatched vectors")
    values = np.load(path, mmap_mode="r")
    if values.shape != (manifest["count"], 384):
        raise ValueError("Unexpected vector shape")
    return values
