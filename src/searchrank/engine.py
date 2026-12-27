"""One serving path for CLI, API and UI. Never opens queries or judgments."""

from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
import pyarrow.parquet as pq

from .common import checksum, digest, read, revision, save
from .dense import Encoder, build_vectors, vector_key, vectors
from .features import NAMES, attributes, fusion, rank, rrf
from .lexical import Index, lexical_key
from .text import document, tokens

METHODS = ("bm25", "tfidf", "phrase", "dense", "rrf", "fusion", "ranker", "cascade")


def products(root: Path, meta: dict) -> list[dict]:
    file = root / "products.parquet"
    if checksum(file) != meta["catalog"]:
        raise ValueError("Catalog hash mismatch")
    rows = pq.read_table(file).to_pylist()
    if any(row["id"] != i for i, row in enumerate(rows)) or len(rows) != meta["count"]:
        raise ValueError("Misaligned IDs")
    return rows


def build(root: Path, dense: bool = False) -> None:
    meta = read(root / "manifest.json")
    if dense:
        build_vectors(root, Encoder())
    reusable = (root / "index.json").exists() and (root / "postings.npz").exists()
    if reusable:
        previous = read(root / "index.json")
        reusable = (
            previous["key"] == lexical_key(meta, False)
            and checksum(root / "postings.npz") == previous["sha256"]
        )
    if not reusable:
        index = Index.build(products(root, meta))
        index.persist(root, meta)
    save(
        root / "active.json",
        dict(key=meta["key"], dense=dense, vector=vector_key(meta) if dense else None),
    )


def cascade(order: list[int], scores: np.ndarray) -> list[int]:
    n = min(20, len(order))
    if len(scores) != n:
        raise ValueError("Cascade head mismatch")
    return rank(np.array(order[:n]), scores) + order[n:]


def elapsed(start: float) -> float:
    return (perf_counter() - start) * 1000


@dataclass
class Pool:
    ids: np.ndarray
    x: np.ndarray
    lists: dict[str, list[int]]
    times: dict[str, float]

    def simple(self, alpha: float) -> dict[str, np.ndarray]:
        votes = rrf(list(self.lists.values()))
        result = dict(
            bm25=self.x[:, 0],
            tfidf=self.x[:, 1],
            phrase=self.x[:, 0] + 0.5 * self.x[:, NAMES.index("phrase")],
            rrf=np.array([votes.get(i, 0) for i in self.ids]),
        )
        if "dense" in self.lists:
            result.update(dense=self.x[:, 2], fusion=fusion(self.x[:, 0], self.x[:, 2], alpha))
        return result


class Engine:
    def __init__(self, root: Path, trained: bool = True, cross: bool = False):
        self.root = root
        self.meta = read(root / "manifest.json")
        self.items = products(root, self.meta)
        self.index = Index.load(root, self.meta)
        active = read(root / "active.json")
        if active["key"] != self.meta["key"]:
            raise ValueError("Stale catalog")
        self.matrix = self.encoder = self.model = self.cross = None
        if active["dense"]:
            if active["vector"] != vector_key(self.meta):
                raise ValueError("Stale dense index")
            self.matrix = vectors(root, self.meta)
            self.encoder = Encoder()
        self.params = {"k1": 1.2, "b": 0.75, "alpha": 0.5}
        self.key = digest(
            [active, read(root / "index.json"), revision("engine", "features", "train", "metrics")]
        )
        self.methods = ["bm25", "tfidf", "phrase", "rrf"]
        if self.encoder:
            self.methods += ["dense", "fusion"]
        if trained and (root / "decision.json").exists():
            import lightgbm as lgb

            decision = read(root / "decision.json")
            if (
                decision["key"] != self.key
                or checksum(root / "ranker.txt") != decision["model_sha"]
            ):
                raise ValueError("Stale model. Re-run train.")
            self.params = decision["params"]
            self.model = lgb.Booster(model_file=str(root / "ranker.txt"))
            self.methods.append("ranker")
            if cross:
                self.cross = Encoder("cross")
                self.methods.append("cascade")

    def pool(
        self,
        query: str,
        judged_ids: np.ndarray | None = None,
        vector: np.ndarray | None = None,
        method: str | None = None,
    ) -> Pool:
        """Only the judged evaluator supplies IDs. Retrieval always starts with the entire catalog."""
        start = perf_counter()
        if method == "dense":
            bm = tf = np.zeros(len(self.items))
        else:
            bm, tf, _ = self.index.score(query, judged_ids, self.params["k1"], self.params["b"])
        times = {"lexical_ms": elapsed(start)}
        use_dense = self.encoder is not None and method not in {"bm25", "tfidf", "phrase"}
        start = perf_counter()
        if use_dense and vector is None:
            vector = self.encoder.encode([query])[0]
        times["encode_ms"] = elapsed(start)
        start = perf_counter()
        if use_dense:
            dense = (self.matrix if judged_ids is None else self.matrix[judged_ids]) @ vector
        else:
            dense = np.zeros(len(bm))
        times["dot_ms"] = elapsed(start)
        start = perf_counter()
        scores = {"bm25": bm, "tfidf": tf}
        if use_dense:
            scores["dense"] = dense
        if judged_ids is None:
            lists = {}
            for name, values in scores.items():
                eligible = np.arange(len(values)) if name == "dense" else np.flatnonzero(values > 0)
                lists[name] = rank(eligible, values[eligible], 100)
            ids = np.array(sorted(set().union(*lists.values())), dtype=int)
            raw = [v[ids] for v in (bm, tf, dense)]
        else:
            ids = judged_ids
            lists = {name: rank(ids, values) for name, values in scores.items()}
            raw = [bm, tf, dense]
        times["candidates_ms"] = elapsed(start)
        start = perf_counter()
        extra = (
            attributes(query, [self.items[i] for i in ids])
            if method in {None, "ranker", "cascade", "phrase"}
            else np.zeros((len(ids), len(NAMES) - 3))
        )
        times["features_ms"] = elapsed(start)
        return Pool(ids, np.column_stack([*raw, extra]), lists, times)

    def predict(self, x: np.ndarray) -> np.ndarray:
        if self.model is None:
            raise LookupError("Ranker unavailable")
        return self.model.predict(x, num_threads=2) if len(x) else np.array([])

    def rerank(self, query: str, order: list[int]) -> tuple[list[int], dict]:
        if not order:
            return [], {}
        if not self.cross:
            raise LookupError("Cross-encoder unavailable")
        logits = self.cross.encode([(query, document(self.items[i])) for i in order[:20]])
        return cascade(order, logits), dict(zip(order[:20], map(float, logits), strict=True))

    def search(self, query: str, k: int = 10, method: str = "bm25") -> dict:
        start = perf_counter()
        if not 1 <= k <= 100 or not tokens(query) or len(query) > 256:
            raise ValueError("Enter 1–256 characters with a word or number and k in 1–100")
        if method not in self.methods:
            raise LookupError(f"Unavailable method: {method}")
        pool = self.pool(query, method=method)
        step = perf_counter()
        logits = {}
        if method in pool.lists:
            order = pool.lists[method]
            values = pool.x[:, NAMES.index(method)]
        else:
            values = (
                self.predict(pool.x)
                if method in {"ranker", "cascade"}
                else pool.simple(self.params["alpha"])[method]
            )
            order = rank(pool.ids, values)
        pool.times["rank_ms"] = elapsed(step)
        before = order
        if method == "cascade":
            step = perf_counter()
            order, logits = self.rerank(query, order)
            pool.times["cross_ms"] = elapsed(step)
        positions = {pid: i for i, pid in enumerate(pool.ids)}
        results = []
        for r, i in enumerate(order[:k], 1):
            pos = positions[i]
            row = self.items[i]
            results.append(
                dict(
                    product_id=row["pid"],
                    title=row["title"],
                    rank=r,
                    before_rank=before.index(i) + 1
                    if method == "cascade"
                    else (pool.lists["bm25"].index(i) + 1 if i in pool.lists["bm25"] else None),
                    score=logits.get(i, float(values[pos])),
                    stage="cross" if i in logits else ("ranker" if method == "cascade" else method),
                    channels={
                        name: float(pool.x[pos, NAMES.index(name)])
                        for name in pool.lists
                        if method != "dense" or name == "dense"
                    },
                )
            )
        suggestions = self.index.suggest(query)
        pool.times["total_ms"] = elapsed(start)
        return dict(method=method, results=results, timings=pool.times, suggestions=suggestions)

    def product(self, pid: str) -> dict:
        import bisect

        pos = bisect.bisect_left(self.items, pid, key=lambda r: r["pid"])
        if pos == len(self.items) or self.items[pos]["pid"] != pid:
            raise KeyError(pid)
        return self.items[pos]

    def explain(self, query: str, pid: str) -> dict:
        if not tokens(query) or len(query) > 256:
            raise ValueError("Invalid query")
        item = self.product(pid)
        ids = np.array([item["id"]])
        pool = self.pool(query, ids)
        details = self.index.score(query, ids, self.params["k1"], self.params["b"], True)[2]
        result = dict(
            product=item,
            terms=details,
            parameters=self.params,
            doc_length=int(self.index.lengths[ids[0]]),
            avg_length=self.index.avg,
            N=self.index.n,
            features=dict(zip(NAMES, pool.x[0].tolist(), strict=True)),
        )
        if self.model:
            contrib = self.model.predict(pool.x, pred_contrib=True, num_threads=2)[0]
            result["ranker_contributions"] = dict(
                zip([*NAMES, "bias"], contrib.tolist(), strict=True)
            )
        return result
