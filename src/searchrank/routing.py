"""Choose a convex score weight using query-only features and grouped out-of-fold predictions."""

import numpy as np

from .features import fusion, rank
from .metrics import judged
from .text import normalize, tokens


def query_features(query: str) -> list[float]:
    words = tokens(query)
    return [
        len(words),
        sum(any(c.isdigit() for c in w) for w in words),
        sum(len(w) for w in words) / max(1, len(words)),
        float("-" in query),
    ]


def weight(router: dict, query: str) -> float:
    return float(np.clip(np.dot(query_features(query), router["coef"]) + router["bias"], 0, 1))


def fit_router(groups: list, pools: list) -> dict:
    from sklearn.linear_model import Ridge
    from sklearn.metrics import mean_absolute_error
    from sklearn.model_selection import GroupKFold

    x = np.array([query_features(g.query) for g in groups])
    keys = [normalize(g.query) for g in groups]
    if len(set(keys)) < 2:
        return dict(coef=[0.0] * 4, bias=0.5)

    def quality(i, a):
        p = pools[i]
        return judged(rank(p.ids, fusion(p.x[:, 0], p.x[:, 2], a)), groups[i].labels)["ndcg10"] or 0

    # Fit a per-fold calibrator. Targets for the final router are held-out estimates only.
    targets = np.array(
        [max([0.5, 0.25, 0.75, 0.0, 1.0], key=lambda a, i=i: quality(i, a)) for i in range(len(x))]
    )
    oof = np.empty(len(x))
    for train, valid in GroupKFold(min(5, len(set(keys)))).split(x, groups=keys):
        assert not set(np.array(keys)[train]) & set(np.array(keys)[valid])
        oof[valid] = Ridge(alpha=10).fit(x[train], targets[train]).predict(x[valid])
    model = Ridge(alpha=1).fit(x, oof)
    return dict(
        coef=model.coef_.tolist(),
        bias=float(model.intercept_),
        oof_mae=mean_absolute_error(targets, oof),
        groups=len(x),
    )
