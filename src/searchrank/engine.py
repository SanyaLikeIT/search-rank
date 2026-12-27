"""One serving path for CLI, API and UI. Never opens queries or judgments."""

from dataclasses import dataclass
from pathlib import Path
from threading import RLock
from time import perf_counter

import numpy as np
import pyarrow.parquet as pq

from . import trees
from .backends import Neighbors
from .common import checksum, digest, read, revision, save
from .dense import Encoder, build_vectors, vector_key, vectors
from .features import NAMES, attributes, fusion, rank, rrf
from .lexical import Index, lexical_key
from .options import Options, alternate, feedback, matches, transform
from .routing import weight
from .text import document, tokens
from .verify import evaluation_code

DEFAULT_OPTIONS = Options()
METHODS = (
    "bm25",
    "tfidf",
    "phrase",
    "dense",
    "rrf",
    "fusion",
    "ranker",
    "cascade",
    "catboost",
    "xgboost",
    "adaptive",
    "elastic",
)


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
    def __init__(self, root: Path, trained: bool = True, cross: bool = False, gpu: bool = False):
        self.root = root
        self.meta = read(root / "manifest.json")
        self.items = products(root, self.meta)
        self.index = Index.load(root, self.meta)
        active = read(root / "active.json")
        if active["key"] != self.meta["key"]:
            raise ValueError("Stale catalog")
        self.matrix = self.encoder = self.model = self.cross = None
        from .exchange import imported

        self.import_meta, self.matrix = imported(root, "dense", self.meta["catalog"])
        self.cross_values = {}
        if self.import_meta:
            self.encoder = Encoder()
        elif active["dense"]:
            if active["vector"] != vector_key(self.meta):
                raise ValueError("Stale dense index")
            self.matrix = vectors(root, self.meta)
            self.encoder = Encoder()
        self.params = {"k1": 1.2, "b": 0.75, "alpha": 0.5}
        self.extras = {}
        self.router = None
        self.neighbors = None
        self.lexical_variant = None
        self.lock = RLock()
        decision = None
        self.training_key = digest(
            [
                active,
                read(root / "index.json"),
                revision("engine", "features", "train", "metrics", "trees", "routing", "options"),
                self.import_meta
                or (
                    read(root / "vectors" / active["vector"] / "ready.json")
                    if active["dense"]
                    else None
                ),
            ]
        )
        self.methods = ["bm25", "tfidf", "phrase", "rrf"]
        if self.encoder:
            self.methods += ["dense", "fusion"]
        if trained and (root / "decision.json").exists():
            import lightgbm as lgb

            decision = read(root / "decision.json")
            if (
                decision["key"] != self.training_key
                or checksum(root / "ranker.txt") != decision["model_sha"]
            ):
                raise ValueError("Stale model. Re-run train.")
            self.params = decision["params"]
            self.model = lgb.Booster(model_file=str(root / "ranker.txt"))
            self.methods.append("ranker")
            if cross:
                self.cross = Encoder("cross")
                self.methods.append("cascade")

            self.router = decision.get("router")
            self.extras = {
                k: trees.load_model(root, k, v) for k, v in decision.get("extras", {}).items()
            }
            self.methods.extend(self.extras)
            if self.router:
                self.methods.append("adaptive")
        self.providers = []
        if gpu:
            from .accelerate import enable_cuda

            self.providers = [enable_cuda(model) for model in (self.encoder, self.cross) if model]
        self.key = digest(
            [
                self.training_key,
                decision,
                evaluation_code(),
                bool(self.cross),
                [p["provider"] for p in self.providers],
            ]
        )

        if self.cross:
            info, values = imported(root, "cross", self.meta["catalog"])
            if info:
                expected = digest([self.training_key, decision, evaluation_code(), False, []])
                if info["engine"] != expected:
                    raise ValueError("Imported cascade is stale")
                self.cross_values = values
                self.key = digest([self.key, info])

    def neighbors_for(self, options: Options):
        if options.backend == "exact" and options.dim == 384:
            return None
        if self.matrix is None:
            raise LookupError("Dense vectors unavailable")
        with self.lock:
            if self.neighbors is None or (self.neighbors.backend, self.neighbors.dim) != (
                options.backend,
                options.dim,
            ):
                self.neighbors = None
                try:
                    self.neighbors = Neighbors(self.root, self.meta, options.backend, options.dim)
                except (FileNotFoundError, ValueError) as exc:
                    raise LookupError("Missing or incompatible ANN index") from exc
            return self.neighbors

    def lexical_for(self, options: Options) -> Index:
        if not any(options.transforms):
            return self.index
        with self.lock:
            if not self.lexical_variant or self.lexical_variant[0] != options.transforms:
                self.lexical_variant = None
                self.lexical_variant = (
                    options.transforms,
                    alternate(self.items, *options.transforms),
                )
            return self.lexical_variant[1]

    def pool(
        self,
        query: str,
        judged_ids: np.ndarray | None = None,
        vector: np.ndarray | None = None,
        method: str | None = None,
        options: Options = DEFAULT_OPTIONS,
    ) -> Pool:
        """Only the judged evaluator supplies IDs. Retrieval always starts with the entire catalog."""
        start = perf_counter()
        filtered = bool(options.brand or options.color or options.positional)
        eligible = np.arange(len(self.items)) if judged_ids is None else judged_ids
        if filtered and judged_ids is None:
            if options.positional and not any(options.transforms):
                first = tokens(query)
                eligible = (
                    self.index.postings(first[0])[0]
                    if first and first[0] in self.index.terms
                    else np.array([], dtype=int)
                )
            eligible = np.array(
                [i for i in eligible if matches(self.items[i], options, query)], dtype=int
            )
        if method == "dense":
            bm = tf = np.zeros(len(self.items))
        else:
            index = self.lexical_for(options)
            text = transform(query, options.fold_accents, options.lemmatize)
            bm, tf, _ = index.score(text, judged_ids, self.params["k1"], self.params["b"])
            if options.expand and judged_ids is None:
                more = feedback(index, self.items, text, bm, eligible)
                if more:
                    boost, cos, _ = index.score(
                        " ".join(more), None, self.params["k1"], self.params["b"]
                    )
                    bm += 0.25 * boost
                    tf = 0.75 * tf + 0.25 * cos
        times = {"lexical_ms": elapsed(start)}
        use_dense = self.encoder is not None and method not in {"bm25", "tfidf", "phrase"}
        start = perf_counter()
        if use_dense and vector is None:
            vector = self.encoder.encode([query])[0]
        times["encode_ms"] = elapsed(start)
        start = perf_counter()
        ann = (
            self.neighbors_for(options)
            if use_dense and judged_ids is None and not filtered
            else None
        )
        neighbors = None
        if ann:
            neighbors = ann.select(vector, min(100, len(self.items)))
            dense = None
        elif use_dense:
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
                if name == "dense" and neighbors is not None:
                    lists[name] = rank(neighbors, self.matrix[neighbors] @ vector, 100)
                else:
                    found = eligible if name == "dense" else eligible[values[eligible] > 0]
                    lists[name] = rank(found, values[found], 100)
            ids = np.array(sorted(set().union(*lists.values())), dtype=int)
            raw = [bm[ids], tf[ids], self.matrix[ids] @ vector if ann else dense[ids]]
        else:
            ids = judged_ids
            lists = {name: rank(ids, values) for name, values in scores.items()}
            raw = [bm, tf, dense]
        times["candidates_ms"] = elapsed(start)
        start = perf_counter()
        extra = (
            attributes(query, [self.items[i] for i in ids])
            if method in {None, "ranker", "cascade", "xgboost", "catboost", "phrase"}
            else np.zeros((len(ids), len(NAMES) - 3))
        )
        times["features_ms"] = elapsed(start)
        return Pool(ids, np.column_stack([*raw, extra]), lists, times)

    def predict(self, x: np.ndarray, method: str = "ranker") -> np.ndarray:
        if method in self.extras:
            return self.extras[method].predict(x) if len(x) else np.array([])
        if self.model is None:
            raise LookupError("Ranker unavailable")
        return self.model.predict(x, num_threads=2) if len(x) else np.array([])

    def rerank(self, query: str, order: list[int]) -> tuple[list[int], dict]:
        if not order:
            return [], {}
        if not self.cross:
            raise LookupError("Cross-encoder unavailable")
        keys = [(query, self.items[i]["pid"]) for i in order[:20]]
        if all(key in self.cross_values for key in keys):
            logits = np.array([self.cross_values[key] for key in keys])
        else:
            logits = self.cross.encode([(query, document(self.items[i])) for i in order[:20]])
        return cascade(order, logits), dict(zip(order[:20], map(float, logits), strict=True))

    def search(
        self, query: str, k: int = 10, method: str = "bm25", options: Options = DEFAULT_OPTIONS
    ) -> dict:
        start = perf_counter()
        if not 1 <= k <= 100 or not tokens(query) or len(query) > 256:
            raise ValueError("Enter 1–256 characters with a word or number and k in 1–100")
        if method not in self.methods:
            raise LookupError(f"Unavailable method: {method}")
        pool = self.pool(query, method=method, options=options)
        step = perf_counter()
        logits = {}
        if method in pool.lists:
            order = pool.lists[method]
            values = pool.x[:, NAMES.index(method)]
        else:
            if method in {"ranker", "cascade", *self.extras}:
                values = self.predict(pool.x, method)
            elif method == "adaptive":
                values = fusion(pool.x[:, 0], pool.x[:, 2], weight(self.router, query))
            else:
                values = pool.simple(self.params["alpha"])[method]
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
        suggestions = self.index.suggest(query) if options.suggestions else {}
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
            for kind, model in {"ranker": self.model, **self.extras}.items():
                result[kind + "_contributions"] = trees.explain(model, kind, pool.x)
        return result
