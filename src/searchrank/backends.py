"""Versioned CPU neighbor selection. Always rescore the returned union in 384 dimensions."""

import time
from pathlib import Path

import numpy as np

from .common import SEED, atomic, checksum, digest, read, revision, save
from .dense import unit, vector_key
from .features import rank


def binding(root: Path, meta: dict, backend: str, dim: int) -> dict:
    import faiss

    vector = vector_key(meta)
    return dict(
        catalog=meta["catalog"],
        split=meta["split_hash"],
        key=vector,
        vectors=(
            read(root / "imported/dense.json")["values_sha"]
            if (root / "imported/dense.json").exists()
            else read(root / "vectors" / vector / "ready.json")["sha256"]
        ),
        code=revision("backends"),
        backend=backend,
        dim=dim,
        version=faiss.__version__,
        M=32,
        efConstruction=80,
        metric="ip",
        seed=SEED,
    )


def build_ann(engine, backend: str, dim: int = 384) -> dict:
    import faiss
    from sklearn.decomposition import PCA

    from .train import groups

    if (
        engine.matrix is None
        or dim not in (64, 128, 384)
        or backend not in ("hnsw", "flat", "exact")
    ):
        raise ValueError("Expected a dense index and supported geometry")
    start = time.perf_counter()
    meta = binding(engine.root, engine.meta, backend, dim)
    folder = engine.root / "ann" / f"{backend}-{dim}"
    matrix = engine.matrix
    paths = []
    if dim != 384:
        ids = np.unique(np.concatenate([g.ids for g in groups(engine.root, "fit")]))
        sample = np.random.default_rng(SEED).choice(ids, min(10000, len(ids)), replace=False)
        pca = PCA(n_components=dim, random_state=SEED).fit(matrix[sample])
        matrix = unit((matrix - pca.mean_) @ pca.components_.T)
        paths.append(folder / "pca.npz")
        with atomic(paths[-1]) as tmp, tmp.open("wb") as file:
            np.savez(file, mean=pca.mean_, components=pca.components_)
    if backend == "exact":
        paths.append(folder / "exact.npy")
        with atomic(paths[-1]) as tmp, tmp.open("wb") as f:
            np.save(f, matrix)
    else:
        faiss.omp_set_num_threads(1)
        try:
            index = (
                faiss.IndexFlatIP(dim)
                if backend == "flat"
                else faiss.IndexHNSWFlat(dim, 32, faiss.METRIC_INNER_PRODUCT)
            )
            if backend == "hnsw":
                index.hnsw.efConstruction = 80
            index.add(matrix)
            paths.append(folder / "index.faiss")
            with atomic(paths[-1]) as tmp:
                faiss.write_index(index, str(tmp))
        finally:
            faiss.omp_set_num_threads(2)
    result = dict(
        binding=meta,
        files={p.name: checksum(p) for p in paths},
        bytes=sum(p.stat().st_size for p in paths),
        build_s=time.perf_counter() - start,
    )
    save(folder / "meta.json", result)
    return result


class Neighbors:
    def __init__(self, root: Path, meta: dict, backend: str, dim: int):
        import faiss

        folder = root / "ann" / f"{backend}-{dim}"
        info = read(folder / "meta.json")
        required = {"index.faiss" if backend != "exact" else "exact.npy"}
        if dim != 384:
            required.add("pca.npz")
        if (
            info["binding"] != binding(root, meta, backend, dim)
            or set(info["files"]) != required
            or any(checksum(folder / k) != v for k, v in info["files"].items())
        ):
            raise ValueError("Incompatible ANN index")
        self.key = digest(info)
        self.dim = dim
        self.backend = backend
        if dim != 384:
            with np.load(folder / "pca.npz", allow_pickle=False) as data:
                self.mean, self.components = data["mean"], data["components"]
        if backend == "exact":
            self.matrix = np.load(folder / "exact.npy", mmap_mode="r")
        else:
            self.index = faiss.read_index(str(folder / "index.faiss"))
            if (
                self.index.metric_type != faiss.METRIC_INNER_PRODUCT
                or self.index.ntotal != meta["count"]
                or self.index.d != dim
            ):
                raise ValueError("Invalid FAISS geometry")
            if backend == "hnsw":
                self.index.hnsw.efSearch = 128

    def select(self, vector: np.ndarray, k: int) -> np.ndarray:
        if self.dim != 384:
            vector = unit((vector - self.mean) @ self.components.T)
        if self.backend == "exact":
            return np.array(rank(np.arange(len(self.matrix)), self.matrix @ vector, k))
        _, found = self.index.search(vector[None, :], k)
        return found[0][found[0] >= 0]
