"""Optional ONNX experiments with explicit provider and memory reporting."""

import subprocess
from pathlib import Path

import numpy as np

from .common import CFG, atomic, checksum, digest, save
from .dense import Encoder
from .download import download
from .text import document

E5 = "ffb93f3bd4047442299a41ebb6fa998a38507c52"
E5_HASH = "4b8205be2a3c5fc53c6534d76a2012064f7309c162b806f2889c6ec8ec4fdcba"


def fetch_e5() -> None:
    for name, key in [
        ("model.onnx", E5_HASH),
        ("tokenizer.json", CFG["cross"]["tokenizer_sha256"]),
    ]:
        download(
            f"https://huggingface.co/intfloat/e5-small-v2/resolve/{E5}/{name}",
            Path("models") / E5 / name,
            key,
        )


class E5Encoder(Encoder):
    def __init__(self):
        import onnxruntime as ort
        from tokenizers import Padding, Tokenizer, Truncation

        root = Path("models") / E5
        if (
            checksum(root / "model.onnx") != E5_HASH
            or checksum(root / "tokenizer.json") != CFG["cross"]["tokenizer_sha256"]
        ):
            raise ValueError("Invalid E5 model")
        self.tokenizer = Tokenizer.from_file(str(root / "tokenizer.json")).compile()
        self.pad = Padding()
        self.truncate = Truncation(512)
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        self.model = ort.InferenceSession(
            str(root / "model.onnx"), options, providers=["CPUExecutionProvider"]
        )
        self.kind = "dense"

    def embed(self, texts: list[str], query: bool) -> np.ndarray:
        prefix = "query: " if query else "passage: "
        return self.encode([prefix + t for t in texts])


def memory() -> int | None:
    try:
        return int(
            subprocess.check_output(
                ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                stderr=subprocess.DEVNULL,
                timeout=4,
            ).splitlines()[0]
        )
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def enable_cuda(encoder: Encoder) -> dict:
    import onnxruntime as ort

    report = {
        "provider": "CPUExecutionProvider",
        "before_mib": memory(),
        "available": ort.get_available_providers(),
    }
    if "CUDAExecutionProvider" not in report["available"]:
        return report
    texts = (
        ["nova camera", "wireless mouse"]
        if encoder.kind == "dense"
        else [("camera", "nova camera")]
    )
    cpu = encoder.encode(texts)
    try:
        encoder.model.set_providers(
            [("CUDAExecutionProvider", {"use_tf32": "0"}), "CPUExecutionProvider"]
        )
        if encoder.model.get_providers()[0] == "CUDAExecutionProvider":
            gpu = encoder.encode(texts)
            report.update(
                provider="CUDAExecutionProvider",
                after_mib=memory(),
                max_error=float(np.max(np.abs(cpu - gpu))),
            )
            np.testing.assert_allclose(cpu, gpu, rtol=1e-3, atol=1e-4)
    except (RuntimeError, ValueError) as exc:
        report["fallback"] = type(exc).__name__
        encoder.model.set_providers(["CPUExecutionProvider"])
    return report


def compare_e5(engine, queries: list, path: Path) -> dict:
    from .features import rank
    from .metrics import aggregate, judged

    encoder = E5Encoder()
    chosen = sorted({pid for g in queries for pid in g.labels})
    key = digest([engine.meta["catalog"], E5, chosen])
    save(path / "selected.json", dict(key=key, qids=[q.qid for q in queries]))
    chunks = []
    for offset in range(0, len(chosen), 256):
        shard = path / key / f"{offset}.npy"
        if not shard.exists():
            docs = [document(engine.items[i]) for i in chosen[offset : offset + 256]]
            with atomic(shard) as tmp, tmp.open("wb") as file:
                np.save(file, encoder.embed(docs, False))
        chunks.append(np.load(shard, allow_pickle=False))
    vectors = np.vstack(chunks)
    texts = [g.query for g in queries]
    methods = {}
    for name, query_matrix, items in [
        ("e5", encoder.embed(texts, True), vectors),
        ("minilm", engine.encoder.encode(texts), engine.matrix[chosen]),
    ]:
        methods[name] = aggregate(
            [
                judged(rank(g.ids, items[np.searchsorted(chosen, g.ids)] @ v), g.labels)
                for g, v in zip(queries, query_matrix, strict=True)
            ]
        )
    return dict(revision=E5, sample=key, judged=methods)
