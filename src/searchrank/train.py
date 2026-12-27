"""Grouped fit/dev selection. Persist decisions before any test evaluation."""

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pyarrow.parquet as pq

from . import trees
from .common import SEED, atomic, checksum, read, save
from .engine import Engine, Pool
from .features import ATTR, NAMES, rank
from .lexical import Index
from .metrics import LABEL, aggregate, judged
from .routing import fit_router, weight


@dataclass
class Group:
    qid: str
    query: str
    labels: dict[int, str]

    @property
    def ids(self) -> np.ndarray:
        return np.array(sorted(self.labels), dtype=int)


def groups(root: Path, part: str) -> list[Group]:
    meta = read(root / "manifest.json")
    for name in ("queries.parquet", "splits.parquet", "qrels.parquet"):
        if checksum(root / name) != meta["tables"][name]:
            raise ValueError("Mismatched experiment tables")
    ids = pq.read_table(root / "splits.parquet", filters=[("part", "=", part)], columns=["qid"])[
        "qid"
    ].to_pylist()
    filt = [("qid", "in", ids)]
    texts = {
        r["qid"]: r["query"]
        for r in pq.read_table(root / "queries.parquet", filters=filt).to_pylist()
    }
    labels = defaultdict(dict)
    for row in pq.read_table(root / "qrels.parquet", filters=filt).to_pylist():
        labels[row["qid"]][row["id"]] = row["grade"]
    return [Group(i, texts[i], labels[i]) for i in sorted(ids)]


def tune_lexical(engine: Engine, dev: list[Group], stem: bool) -> dict:
    scores = {}
    for k, b in [(1.2, 0.75), (0.8, 0.3), (1.6, 0.5), (1.2, 0.0)]:
        score = aggregate(
            [
                judged(rank(g.ids, engine.index.score(g.query, g.ids, k, b)[0]), g.labels)
                for g in dev
            ]
        )
        scores[f"{k}/{b}"] = score["ndcg10"]
    choice = max(scores, key=scores.get)
    engine.params["k1"], engine.params["b"] = map(float, choice.split("/"))
    if stem:
        stemmed = Index.build(engine.items, stem=True)
        scores["stem_default"] = aggregate(
            [judged(rank(g.ids, stemmed.score(g.query, g.ids)[0]), g.labels) for g in dev]
        )["ndcg10"]
    return scores


def blocks(engine: Engine, queries: list[Group]) -> list[Pool]:
    vectors = (
        engine.encoder.encode([g.query for g in queries])
        if engine.encoder
        else [None] * len(queries)
    )
    return [engine.pool(g.query, g.ids, v) for g, v in zip(queries, vectors, strict=True)]


def matrix(queries: list[Group], pools: list[Pool]) -> tuple:
    sizes = []
    labels = []
    for group, pool in zip(queries, pools, strict=True):
        if not np.array_equal(group.ids, pool.ids):
            raise ValueError("Misaligned group IDs")
        sizes.append(len(pool.ids))
        labels.extend(LABEL[group.labels[i]] for i in pool.ids)
    x = np.vstack([pool.x for pool in pools])
    assert sum(sizes) == len(labels) == len(x)
    return x, np.array(labels), sizes


def evaluate_predictions(dev: list[Group], pred: np.ndarray) -> float:
    offset = 0
    rows = []
    for group in dev:
        ids = group.ids
        rows.append(judged(rank(ids, pred[offset : offset + len(ids)]), group.labels))
        offset += len(ids)
    assert offset == len(pred)
    return aggregate(rows)["ndcg10"]


def train(root: Path, stem: bool = False, extra: bool = False) -> dict:
    engine = Engine(root, trained=False)
    fit, dev = groups(root, "fit"), groups(root, "dev")
    if not fit or not dev:
        raise ValueError("Need non-empty fit and dev partitions")
    lexical = tune_lexical(engine, dev, stem)
    pools = blocks(engine, dev)
    x_dev, y_dev, vgroup = matrix(dev, pools)
    fit_pools = blocks(engine, fit)
    router = fit_router(fit, fit_pools) if engine.encoder else None
    x, y, group = matrix(fit, fit_pools)
    del fit_pools
    baseline = {}
    for alpha in (0.25, 0.5, 0.75):
        runs = defaultdict(list)
        for g, p in zip(dev, pools, strict=True):
            for name, scores in p.simple(alpha).items():
                runs[name].append(judged(rank(p.ids, scores), g.labels))
        for name, rows in runs.items():
            baseline[name if name != "fusion" else f"fusion_{alpha}"] = aggregate(rows)["ndcg10"]
    blends = [name for name in baseline if name.startswith("fusion_")]
    if blends:
        selected = max(blends, key=baseline.get)
        engine.params["alpha"] = float(selected.split("_")[1])
    winner = max(baseline, key=baseline.get)
    if winner in blends:
        winner = "fusion"

    def fit_one(leaves: int, rate: float, omit: set) -> tuple:
        keep = [i for i, k in enumerate(NAMES) if k not in omit]
        model = lgb.LGBMRanker(
            objective="lambdarank",
            label_gain=[0, 1, 10, 100],
            n_estimators=100,
            num_leaves=leaves,
            learning_rate=rate,
            random_state=SEED,
            min_child_samples=3 if len(x) < 500 else 20,
            n_jobs=2,
            deterministic=True,
            force_col_wise=True,
            verbosity=-1,
        )
        model.fit(
            x[:, keep],
            y,
            group=group,
            eval_X=x_dev[:, keep],
            eval_y=y_dev,
            eval_group=[vgroup],
            eval_at=[10],
            feature_name=[NAMES[i] for i in keep],
            callbacks=[lgb.early_stopping(10, verbose=False)],
        )
        booster = model.booster_
        score = evaluate_predictions(dev, booster.predict(x_dev[:, keep], num_threads=2))
        return score, booster

    grid = {}
    best = -1
    for leaves in (7, 15):
        for rate in (0.05, 0.1):
            value, candidate = fit_one(leaves, rate, set())
            grid[f"{leaves}/{rate}"] = value
            if value > best:
                best, model, params = value, candidate, (leaves, rate)
    ablations = {"no_attributes": fit_one(*params, ATTR)[0]}
    if engine.encoder:
        ablations["no_semantic"] = fit_one(*params, {"dense"})[0]
    with atomic(root / "ranker.txt") as tmp:
        model.save_model(str(tmp))
    extras = {}
    if extra:
        for kind in ("xgboost", "catboost"):
            scores = {}
            best_extra = -1
            for leaves in (7, 15):
                for rate in (0.05, 0.1):
                    candidate = trees.train_extra(
                        kind, (x, y, group), (x_dev, y_dev, vgroup), leaves, rate
                    )
                    result = evaluate_predictions(dev, candidate.predict(x_dev))
                    scores[f"{leaves}/{rate}"] = result
                    if result > best_extra:
                        best_extra = result
                        extras[kind] = trees.store_model(root, kind, candidate)
            extras[kind]["grid_dev"] = scores
    if router:
        router["dev_ndcg10"] = aggregate(
            [
                judged(rank(p.ids, p.simple(weight(router, g.query))["fusion"]), g.labels)
                for g, p in zip(dev, pools, strict=True)
            ]
        )["ndcg10"]
    decision = dict(
        key=engine.training_key,
        router=router,
        extras=extras,
        seed=SEED,
        params=engine.params,
        lexical_dev=lexical,
        baseline_dev=baseline,
        primary=winner,
        grid_dev=grid,
        ranker_dev=best,
        ranker_params=params,
        trees=model.current_iteration(),
        ablations_dev=ablations,
        model_sha=checksum(root / "ranker.txt"),
    )
    save(root / "decision.json", decision)
    return decision
