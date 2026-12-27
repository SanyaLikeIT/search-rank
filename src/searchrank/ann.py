"""Development-only vector neighborhood fidelity and known-positive recall."""

import gc
import time
from pathlib import Path

import faiss
import numpy as np
import psutil
from sklearn.decomposition import PCA

from .common import SEED, save
from .dense import unit
from .engine import Engine, elapsed
from .features import rank
from .metrics import aggregate, retrieval
from .train import groups


def index_for(dim: int, m: int):
    return faiss.IndexHNSWFlat(dim, m, faiss.METRIC_INNER_PRODUCT) if m else faiss.IndexFlatIP(dim)


def overlap(found: np.ndarray, reference: np.ndarray) -> float:
    return float(
        np.mean([len(set(a) & set(b)) / len(b) for a, b in zip(found, reference, strict=True)])
    )


def sweep(root: Path, limit: int = 400, legacy: bool = False) -> list[dict]:
    faiss.omp_set_num_threads(2)
    engine = Engine(root)
    if engine.encoder is None:
        raise ValueError("Dense index required")
    dev = groups(root, "dev")[:limit]
    fit = np.unique(np.concatenate([g.ids for g in groups(root, "fit")]))
    sample = np.random.default_rng(SEED).choice(fit, min(10000, len(fit)), replace=False)
    base = engine.matrix
    q = engine.encoder.encode([g.query for g in dev])
    k = min(100, len(base))
    ids = np.arange(len(base))
    original = np.array([rank(ids, base @ v, k) for v in q])
    rows = []
    for dim in [384, 128, 64]:
        if dim != 384 and len(sample) < dim:
            continue
        if dim == 384:
            matrix, queries = base, q
        else:
            pca = PCA(n_components=dim, random_state=SEED).fit(base[sample])
            matrix, queries = unit(pca.transform(base)), unit(pca.transform(q))
        exact = np.array([rank(ids, matrix @ v, k) for v in queries]) if dim != 384 else original
        for m in (0, 16, 32):
            start = time.perf_counter()
            index = index_for(dim, m)
            if m:
                index.hnsw.efConstruction = 80
            # Single-thread graph insertion makes neighbor construction reproducible.
            faiss.omp_set_num_threads(1)
            index.add(matrix)
            faiss.omp_set_num_threads(2)
            build_ms = elapsed(start)
            size = int(faiss.serialize_index(index).nbytes)
            for ef in ([32, 64, 128] if legacy else [100, 128, 256]) if m else [0]:
                if m:
                    index.hnsw.efSearch = max(k, ef)
                start = time.perf_counter()
                _, found = index.search(queries, k)
                search_ms = elapsed(start) / len(dev)
                timings = []
                for v in queries:
                    t = time.perf_counter()
                    index.search(v[None, :], k)
                    timings.append(elapsed(t))
                recall = aggregate(
                    [
                        retrieval(a.tolist(), g.labels, a.tolist())
                        for a, g in zip(found, dev, strict=True)
                    ]
                )
                rows.append(
                    dict(
                        dim=dim,
                        p50_ms=float(np.median(timings)),
                        p95_ms=float(np.percentile(timings, 95)),
                        rss_mib=psutil.Process().memory_info().rss / 2**20,
                        catalog=engine.meta["catalog"],
                        M=m,
                        k=k,
                        metric="inner product",
                        ef_requested=ef,
                        ef_effective=max(k, ef) if m else None,
                        ef_construction=80 if m else None,
                        build_threads=1,
                        search_threads=2,
                        insertion="ascending dense id",
                        queries=len(dev),
                        bytes=size,
                        build_ms=build_ms,
                        ms_per_query=search_ms,
                        exact_vs_original=overlap(exact, original),
                        neighbors_vs_exact=overlap(found, exact),
                        known_exact_recall=recall[f"known_recall{100}"],
                    )
                )
                save(root / ("ann-legacy.json" if legacy else "ann-dev.json"), rows)
            del index
            gc.collect()
        del matrix
    return rows
