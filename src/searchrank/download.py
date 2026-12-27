"""Explicit, bounded, unauthenticated downloads of pinned public assets."""

import json
import shutil
import time
from datetime import UTC, datetime
from pathlib import Path
from urllib.request import urlopen

from .common import CFG, atomic, checksum, doctor, save

PREFIX = "shopping_queries_dataset_"
OFFICIAL = {
    "examples": "4a735b693b4a424a6fc67f5be6e4c811495c488bbf66d02a602d308b2744263a",
    "products": "25124442d064d64b26f74082d6fa09438d679efc0c183cf28d19064a2b65a265",
}


def download(url: str, path: Path, expected: str | None = None) -> None:
    print("Checking", path, flush=True)
    if path.exists():
        if expected and checksum(path) != expected:
            raise ValueError(f"Existing file differs from pinned source: {path}")
        return
    for attempt in range(3):
        try:
            with atomic(path) as tmp:
                with urlopen(url, timeout=45) as src, tmp.open("wb") as out:
                    shutil.copyfileobj(src, out, 1024**2)
                if expected and checksum(tmp) != expected:
                    raise ValueError(f"Checksum mismatch: {path.name}")
                if path.suffix == ".json":
                    json.loads(tmp.read_text())
                if path.suffix == ".csv" and not tmp.read_bytes().startswith(b"query_id,"):
                    raise ValueError("Invalid sources CSV")
            return
        except (OSError, ValueError):
            if attempt == 2:
                raise
            time.sleep(2**attempt)


def fallback_shards() -> dict[str, str]:
    url = f"https://huggingface.co/api/datasets/tasksource/esci/revision/{CFG['tasksource']}?blobs=true"
    with urlopen(url, timeout=30) as f:
        info = json.load(f)
    if info["sha"] != CFG["tasksource"]:
        raise ValueError("Unexpected fallback revision")
    return {
        Path(x["rfilename"]).name: x["lfs"]["sha256"]
        for x in info["siblings"]
        if x["rfilename"].endswith(".parquet")
    }


def fetch(source: str) -> None:
    status = doctor()
    needed = {"amazon": 1120, "tasksource": 2800, "cross": 90, "dense": 90}[source]
    print(status, "download budget MiB", needed, flush=True)
    if status["disk_free_mib"] < needed + 512:
        raise OSError("Insufficient disk space")
    if source == "amazon":
        base = f"amazon-science/esci-data/{CFG['amazon']}/shopping_queries_dataset/{PREFIX}"
        root = Path("data/amazon")
        for key, sha in OFFICIAL.items():
            download(
                "https://media.githubusercontent.com/media/" + base + key + ".parquet",
                root / (PREFIX + key + ".parquet"),
                sha,
            )
        download(
            "https://raw.githubusercontent.com/" + base + "sources.csv",
            root / (PREFIX + "sources.csv"),
        )
    elif source == "tasksource":
        root = Path("data/tasksource")
        shards = fallback_shards()
        for name, sha in shards.items():
            download(
                f"https://huggingface.co/datasets/tasksource/esci/resolve/{CFG[source]}/data/{name}",
                root / name,
                sha,
            )
        save(root / "shards.json", dict(revision=CFG[source], files=shards))
    else:
        cfg = CFG[source]
        root = Path("models") / cfg["revision"]
        base = f"https://huggingface.co/{cfg['repo']}/resolve/{cfg['revision']}/"
        download(base + "tokenizer.json", root / "tokenizer.json", cfg.get("tokenizer_sha256"))
        download(base + "onnx/model.onnx", root / "model.onnx", cfg["sha256"])
    if not (root / "retrieved.json").exists():
        save(root / "retrieved.json", dict(source=source, date=datetime.now(UTC).isoformat()))


if __name__ == "__main__":
    import sys

    for arg in sys.argv[1:]:
        fetch(arg)
