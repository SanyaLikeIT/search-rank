"""Shared transforms. No identifiers, pool ranks or judgments among model inputs."""

import re
from collections.abc import Sequence

import numpy as np

from .text import normalize, tokens

NAMES = [
    "bm25",
    "tfidf",
    "dense",
    "model",
    "brand",
    "color",
    "numeric_agree",
    "numeric_conflict",
    "coverage",
    "phrase",
    "length",
    "no_brand",
    "no_color",
    "no_title",
    "no_bullet",
]
ATTR = {"model", "brand", "color", "numeric_agree", "numeric_conflict", "no_brand", "no_color"}


def rank(ids: np.ndarray, scores: np.ndarray, k: int | None = None) -> list[int]:
    if len(ids) != len(scores) or not np.isfinite(scores).all():
        raise ValueError("Invalid scores")
    if k and len(scores) > k:
        threshold = np.partition(scores, -k)[-k]
        mask = scores >= threshold
        ids, scores = ids[mask], scores[mask]
    return ids[np.lexsort((ids, -scores))[:k]].tolist()


def rrf(lists: Sequence[list[int]]) -> dict[int, float]:
    scores = {}
    for order in lists:
        for i, pid in enumerate(order, 1):
            scores[pid] = scores.get(pid, 0) + 1 / (60 + i)
    return scores


def scale(x: np.ndarray) -> np.ndarray:
    return (x - x.min()) / np.ptp(x) if len(x) and np.ptp(x) > 0 else np.zeros_like(x)


def fusion(bm: np.ndarray, dense: np.ndarray, alpha: float) -> np.ndarray:
    return alpha * scale(bm) + (1 - alpha) * scale(dense)


def attributes(query: str, products: list[dict]) -> np.ndarray:
    words = tokens(query)
    q = set(words)
    models = {w for w in q if re.search("[0-9]", w) and re.search("[a-z]", w)}
    nums = set(re.findall(r"\d+", " ".join(words)))
    query_text = " " + " ".join(words) + " "
    features = []
    for p in products:
        title = tokens(p["title"])
        terms = set(title)
        numbers = set(re.findall(r"\d+", " ".join(title)))
        brand, color = normalize(p["brand"]), normalize(p["color"])
        features.append(
            [
                bool(models & terms),
                bool(brand and f" {brand} " in query_text),
                bool(color and f" {color} " in query_text),
                len(nums & numbers),
                bool(nums and numbers and nums - numbers),
                len(terms & q) / max(1, len(q)),
                bool(q and query_text in " " + " ".join(title) + " "),
                len(title),
                not brand,
                not color,
                not title,
                not p["bullet"],
            ]
        )
    return np.asarray(features, dtype=np.float32).reshape(
        len(products), -1 if products else len(NAMES) - 3
    )
