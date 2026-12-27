import hashlib
import json
import os
import platform
import shutil
import subprocess
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import psutil

ROOT = Path(__file__).resolve().parents[2]
CFG = json.loads((ROOT / "configs/lab.json").read_text())
SEED = CFG["seed"]


def digest(value: object) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()


def checksum(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def revision(*modules: str) -> str:
    base = Path(__file__).parent
    return digest(
        [
            CFG,
            checksum(ROOT / "requirements-cpu.lock"),
            *[checksum(base / (m + ".py")) for m in ("__init__", "common", *modules)],
        ]
    )


@contextmanager
def atomic(path: Path) -> Iterator[Path]:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(dir=path.parent, prefix=".part-")
    os.close(fd)
    tmp = Path(name)
    try:
        yield tmp
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def save(path: Path, value: Any) -> None:
    with atomic(path) as tmp:
        tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def read(path: Path) -> Any:
    return json.loads(path.read_text())


def doctor() -> dict:
    try:
        gpu = (
            subprocess.run(
                ["nvidia-smi", "--query-gpu=name,memory.free", "--format=csv"],
                capture_output=True,
                timeout=4,
                check=True,
            )
            .stdout.decode()
            .strip()
        )
    except (OSError, subprocess.SubprocessError):
        gpu = "unavailable"
    return dict(
        python=platform.python_version(),
        system=platform.platform(),
        cpu=platform.processor() or platform.machine(),
        threads=2,
        ram_free_mib=psutil.virtual_memory().available // 2**20,
        ram_mib=psutil.virtual_memory().total // 2**20,
        disk_free_mib=shutil.disk_usage(".").free // 2**20,
        cuda_device_free_mib=gpu,
        device="CPU",
    )
