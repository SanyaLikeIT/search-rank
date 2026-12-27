import math
import unicodedata
from collections import Counter
from functools import lru_cache
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from .features import rank
from .lexical import Index
from .text import document, normalize, tokens


class Options(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    backend: Literal["exact", "flat", "hnsw"] = "exact"
    dim: Literal[64, 128, 384] = 384
    brand: str = Field(default="", max_length=100)
    color: str = Field(default="", max_length=100)
    fold_accents: bool = False
    stemming: bool = False
    lemmatize: bool = False
    positional: bool = False
    suggestions: bool = True
    expand: bool = False

    @property
    def transforms(self) -> tuple:
        return self.fold_accents, self.stemming, self.lemmatize


@lru_cache(50000)
def lemma(word: str) -> str:
    from lemminflect import getLemma

    forms = getLemma(word, upos="NOUN", lemmatize_oov=False)
    return forms[0] if forms else word


def transform(text: str, fold: bool, lemmatize: bool) -> str:
    if fold:
        text = "".join(
            c for c in unicodedata.normalize("NFKD", text) if not unicodedata.combining(c)
        )
    if lemmatize:
        text = " ".join(lemma(w) if w.isalpha() else w for w in tokens(text))
    return text


def contiguous(words: list[str], query: list[str]) -> bool:
    if not query:
        return False
    positions = {i for i, w in enumerate(words) if w == query[0]}
    for offset, term in enumerate(query[1:], 1):
        positions.intersection_update(i - offset for i, w in enumerate(words) if w == term)
    return bool(positions)


def matches(row: dict, options: Options, query: str) -> bool:
    if any(
        v and normalize(row[k]) != normalize(v)
        for k, v in [("brand", options.brand), ("color", options.color)]
    ):
        return False
    if options.positional:

        def words(text):
            terms = tokens(transform(text, options.fold_accents, options.lemmatize))
            if options.stemming:
                import snowballstemmer

                stem = snowballstemmer.stemmer("english")
                return [stem.stemWord(t) if t.isalpha() else t for t in terms]
            return terms

        return contiguous(words(row["title"]), words(query))
    return True


def alternate(items: list[dict], fold: bool, stem: bool, lemmatize: bool) -> Index:
    return Index.build(
        [
            dict(title=transform(document(p), fold, lemmatize), brand="", color="", bullet="")
            for p in items
        ],
        stem,
    )


def feedback(
    index: Index, items: list[dict], query: str, scores: np.ndarray, eligible: np.ndarray
) -> list[str]:
    positive = eligible[scores[eligible] > 0]
    best = rank(positive, scores[positive], 5)
    counts = Counter(
        t
        for i in best
        for t in set(tokens(items[i]["title"]))
        if t.isalpha() and len(t) > 3 and t not in tokens(query) and t in index.terms
    )
    # Pseudo-relevance feedback retains only repeated, high-IDF title terms.
    return sorted(
        (t for t in counts if counts[t] >= 2),
        key=lambda t: (-counts[t] * math.log(index.n / len(index.postings(t)[0])), t),
    )[:3]
