"""The judged and retrieval estimands use different populations."""

import math
from collections.abc import Sequence

import numpy as np

from .common import SEED

GAIN = {"I": 0, "C": 0.01, "S": 0.1, "E": 1}
LABEL = {k: i for i, k in enumerate(GAIN)}


def dcg(gains: Sequence[float]) -> float:
    return sum(g / math.log2(i + 2) for i, g in enumerate(gains[:10]))


def judged(order: list[int], labels: dict[int, str]) -> dict:
    if len(order) != len(labels) or set(order) != set(labels):
        raise ValueError("Judged scoring requires every candidate exactly once")
    ideal = dcg(sorted((GAIN[g] for g in labels.values()), reverse=True))
    values = [GAIN[labels[i]] for i in order[:10]]
    exact = [rank for rank, v in enumerate(values, 1) if v == 1]
    count = sum(x == "E" for x in labels.values())
    ap = sum(i / r for i, r in enumerate(exact, 1)) / min(10, count) if count else 0
    return {
        "map10": ap,
        "hit10": int(bool(exact)),
        "ndcg10": dcg(values) / ideal if ideal else None,
        "mrr10": 1 / exact[0] if exact else 0,
        "precision10": len(exact) / 10,
        "zero_idcg": int(not ideal),
        "no_exact": int("E" not in labels.values()),
    }


def retrieval(order: list[int], labels: dict[int, str], union: list[int]) -> dict:
    exact = {i for i, g in labels.items() if g == "E"}
    first = order[:10]
    known = len(set(first) & labels.keys())
    ideal = dcg(sorted([GAIN[x] for x in labels.values()], reverse=True))
    oracle = dcg(sorted([GAIN[labels[i]] for i in set(union) & labels.keys()], reverse=True))
    ranks = [r for r, i in enumerate(first, 1) if i in exact]
    return {
        "known_hit10": int(bool(ranks)) if exact else None,
        "known_map10": sum(i / r for i, r in enumerate(ranks, 1)) / min(10, len(exact))
        if exact
        else None,
        **{
            f"known_recall{k}": len(exact.intersection(order[:k])) / len(exact) if exact else None
            for k in (10, 50, 100)
        },
        "judged10": known / len(first) if first else None,
        "unjudged10": 1 - known / len(first) if first else None,
        "returned10": len(first),
        "no_exact": int(not exact),
        "union_coverage": len(exact.intersection(union)) / len(exact) if exact else None,
        "union_oracle_ndcg10": oracle / ideal if ideal else None,
    }


def aggregate(rows: list[dict]) -> dict:
    if not rows:
        return {"queries": 0}
    out = {"queries": len(rows)}
    for key in rows[0]:
        vals = [r[key] for r in rows if r[key] is not None]
        if key in {"no_exact", "zero_idcg"}:
            out[key] = sum(vals)
        else:
            out[key] = float(np.mean(vals)) if vals else None
            out[key + "_n"] = len(vals)
    return out


def bootstrap(deltas: list[float], n: int = 2000) -> dict:
    if not deltas:
        return dict(n=0)
    rng = np.random.default_rng(SEED)
    values = np.asarray(deltas)
    means = np.array([rng.choice(values, len(values)).mean() for _ in range(n)])
    return dict(
        n=len(values),
        resamples=n,
        delta=float(values.mean()),
        ci95=np.quantile(means, [0.025, 0.975]).tolist(),
    )
