"""CPU tree rankers with consistent grouping and native additive explanations."""

from pathlib import Path

import numpy as np

from .common import SEED, atomic, checksum
from .features import NAMES


def train_extra(kind: str, train: tuple, validation: tuple, leaves: int, rate: float):
    x, y, sizes = train
    dx, dy, dsizes = validation
    if kind == "catboost":
        from catboost import CatBoostRanker

        model = CatBoostRanker(
            loss_function="YetiRank",
            iterations=100,
            learning_rate=rate,
            depth=int(np.log2(leaves + 1)),
            random_seed=SEED,
            thread_count=2,
            verbose=False,
            allow_writing_files=False,
        )
        from catboost import Pool

        model.fit(
            x,
            y,
            group_id=np.repeat(np.arange(len(sizes)), sizes),
            eval_set=Pool(dx, dy, group_id=np.repeat(np.arange(len(dsizes)), dsizes)),
            early_stopping_rounds=10,
        )
        return model
    from xgboost import XGBRanker

    model = XGBRanker(
        objective="rank:ndcg",
        eval_metric="ndcg@10",
        max_leaves=leaves,
        n_estimators=100,
        learning_rate=rate,
        random_state=SEED,
        n_jobs=2,
        early_stopping_rounds=10,
    )
    model.fit(x, y, group=sizes, eval_set=[(dx, dy)], eval_group=[dsizes], verbose=False)
    return model


def store_model(root: Path, kind: str, model) -> dict:
    path = root / (kind + ".ubj" if kind == "xgboost" else kind + ".cbm")
    with atomic(path) as tmp:
        if kind == "xgboost":
            tmp.write_bytes(model.get_booster().save_raw(raw_format="ubj"))
        else:
            model.save_model(str(tmp))
    return dict(file=path.name, sha=checksum(path))


def load_model(root: Path, kind: str, meta: dict):
    path = root / meta["file"]
    if path.parent != root or checksum(path) != meta["sha"]:
        raise ValueError("Corrupt tree model")
    if kind == "catboost":
        from catboost import CatBoostRanker

        model = CatBoostRanker(thread_count=2)
    else:
        from xgboost import XGBRanker

        model = XGBRanker(n_jobs=2)
    model.load_model(str(path))
    return model


def explain(model, kind: str, x: np.ndarray) -> dict:
    if kind == "catboost":
        from catboost import Pool

        values = model.get_feature_importance(Pool(x), type="ShapValues", thread_count=2)[0]
    elif kind == "xgboost":
        from xgboost import DMatrix

        values = model.get_booster().predict(
            DMatrix(x), pred_contribs=True, iteration_range=(0, model.best_iteration + 1)
        )[0]
    else:
        values = model.predict(x, pred_contrib=True, num_threads=2)[0]
    np.testing.assert_allclose(values.sum(), model.predict(x)[0], atol=2e-5, rtol=2e-5)
    return dict(zip([*NAMES, "bias"], values.tolist(), strict=True))
