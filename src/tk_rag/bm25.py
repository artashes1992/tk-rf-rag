"""Okapi BM25 with weighted query terms. Small, dependency-free, easy to test."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Iterable, Mapping


class BM25:
    def __init__(self, docs: Iterable[list[str]], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.term_freqs: list[Counter[str]] = [Counter(doc) for doc in docs]
        self.doc_lens = [sum(tf.values()) for tf in self.term_freqs]
        self.n_docs = len(self.term_freqs)
        self.avg_len = (sum(self.doc_lens) / self.n_docs) if self.n_docs else 0.0
        doc_freq: Counter[str] = Counter()
        for tf in self.term_freqs:
            doc_freq.update(tf.keys())
        # BM25+ style idf that never goes negative for very common terms.
        self.idf = {
            term: math.log(1 + (self.n_docs - df + 0.5) / (df + 0.5)) for term, df in doc_freq.items()
        }

    def score(self, query: Mapping[str, float], index: int) -> float:
        tf = self.term_freqs[index]
        norm = self.k1 * (1 - self.b + self.b * self.doc_lens[index] / (self.avg_len or 1))
        total = 0.0
        for term, weight in query.items():
            freq = tf.get(term)
            if freq:
                total += weight * self.idf[term] * freq * (self.k1 + 1) / (freq + norm)
        return total

    def scores(self, query: Mapping[str, float]) -> list[float]:
        return [self.score(query, i) for i in range(self.n_docs)]

    def top(self, query: Mapping[str, float], k: int) -> list[tuple[int, float]]:
        ranked = sorted(
            ((i, s) for i, s in enumerate(self.scores(query)) if s > 0),
            key=lambda pair: pair[1],
            reverse=True,
        )
        return ranked[:k]
