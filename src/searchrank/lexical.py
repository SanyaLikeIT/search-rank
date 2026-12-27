"""Inspectable term-major postings with document-level and global statistics."""

import math
from array import array
from collections import Counter, defaultdict
from difflib import get_close_matches
from functools import lru_cache
from pathlib import Path

import numpy as np
import snowballstemmer
from scipy.sparse import csr_matrix

from .common import atomic, checksum, digest, read, revision, save
from .text import document, tokens


def lexical_key(manifest: dict, stem: bool) -> str:
    return digest([manifest["catalog"], revision("text", "lexical"), stem])


def contribution(tf: int | np.ndarray, df: int, n: int, length, avg: float, k1: float, b: float):
    inverse = math.log1p((n - df + 0.5) / (df + 0.5))
    return inverse * tf * (k1 + 1) / (tf + k1 * (1 - b + b * length / avg))


class Index:
    def __init__(
        self,
        terms: list[str],
        matrix: csr_matrix,
        lengths: np.ndarray,
        norms: np.ndarray,
        stem: bool,
    ):
        self.terms = {t: i for i, t in enumerate(terms)}
        self.matrix = matrix
        self.lengths = lengths
        self.norms = norms
        self.avg = float(lengths.mean()) or 1.0
        self.n = len(lengths)
        self.stem = stem
        self.buckets = defaultdict(list)
        for word in self.terms:
            bucket = self.buckets[word[:1], len(word)]
            if word.isalpha() and len(bucket) < 256:
                bucket.append(word)

    @staticmethod
    def tokenize(text: str, stemmer) -> list[str]:
        words = tokens(text)
        if stemmer:
            return [stemmer(t) if t.isalpha() else t for t in words]
        return words

    @classmethod
    def build(cls, products: list[dict], stem: bool = False):
        stemmer = lru_cache(100000)(snowballstemmer.stemmer("english").stemWord) if stem else None
        vocab = {}
        offsets = array("i", [0])
        indices = array("i")
        freq = array("i")
        lengths = []
        for product in products:
            words = cls.tokenize(document(product), stemmer)
            lengths.append(len(words))
            for term, count in Counter(words).items():
                indices.append(vocab.setdefault(term, len(vocab)))
                freq.append(count)
            offsets.append(len(freq))
        docs = csr_matrix((freq, indices, offsets), shape=(len(products), len(vocab)))
        matrix = docs.T.tocsr()
        idf = np.log((len(products) + 1) / (1 + np.diff(matrix.indptr))) + 1
        weights = docs.multiply(idf)
        norms = np.sqrt(np.asarray(weights.multiply(weights).sum(axis=1)).ravel())
        return cls(list(vocab), matrix, np.array(lengths), norms, stem)

    def postings(self, term: str) -> tuple[np.ndarray, np.ndarray]:
        idx = self.terms[term]
        a, b = self.matrix.indptr[idx : idx + 2]
        return self.matrix.indices[a:b], self.matrix.data[a:b]

    def suggest(self, query: str) -> dict:
        suggestions = {}
        for word in tokens(query)[:12]:
            if word not in self.terms and word.isalpha() and 4 <= len(word) <= 24:
                candidates = [
                    w for n in range(len(word) - 1, len(word) + 2) for w in self.buckets[word[0], n]
                ]
                choices = get_close_matches(word, candidates, n=2, cutoff=0.78)
                if choices:
                    suggestions[word] = choices
        return suggestions

    def score(
        self,
        query: str,
        ids: np.ndarray | None = None,
        k1: float = 1.2,
        b: float = 0.75,
        explain: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, list]:
        words = self.tokenize(
            query, snowballstemmer.stemmer("english").stemWord if self.stem else None
        )
        length = self.n if ids is None else len(ids)
        bm = np.zeros(length)
        cosine = np.zeros(length)
        details = []
        qnorm = 0
        for word, qtf in Counter(words).items():
            if word not in self.terms:
                continue
            docs, tf = self.postings(word)
            df = len(docs)
            if ids is not None:
                pos = np.searchsorted(docs, ids)
                ok = (pos < df) & (docs[pos.clip(max=df - 1)] == ids)
                tf = tf[pos[ok]]
                docs = ids[ok]
                dest = ok
            else:
                dest = docs
            delta = contribution(tf, df, self.n, self.lengths[docs], self.avg, k1, b)
            bm[dest] += delta
            idf = math.log((1 + self.n) / (1 + df)) + 1
            qnorm += (idf * qtf) ** 2
            cosine[dest] += tf * qtf * idf**2
            if explain:
                details.append(
                    dict(term=word, df=df, tf=int(tf[0]) if len(tf) else 0, bm25=float(delta.sum()))
                )
        denom = math.sqrt(qnorm) * (self.norms if ids is None else self.norms[ids])
        np.divide(cosine, denom, out=cosine, where=denom > 0)
        return bm, cosine, details

    def persist(self, root: Path, manifest: dict) -> None:
        path = root / "postings.npz"
        with atomic(path) as tmp, tmp.open("wb") as file:
            np.savez(
                file,
                terms=list(self.terms),
                ids=self.matrix.indices,
                freq=self.matrix.data,
                ptr=self.matrix.indptr,
                lengths=self.lengths,
                norms=self.norms,
            )
        save(
            root / "index.json",
            dict(key=lexical_key(manifest, self.stem), sha256=checksum(path), stem=self.stem),
        )

    @classmethod
    def load(cls, root: Path, manifest: dict):
        meta = read(root / "index.json")
        path = root / "postings.npz"
        if meta["key"] != lexical_key(manifest, meta["stem"]) or checksum(path) != meta["sha256"]:
            raise ValueError("Stale lexical index")
        with np.load(path, allow_pickle=False) as data:
            terms = data["terms"].tolist()
            lengths = data["lengths"]
            matrix = csr_matrix(
                (data["freq"], data["ids"], data["ptr"]), shape=(len(terms), len(lengths))
            )
            return cls(terms, matrix, lengths, data["norms"], meta["stem"])
