"""A small Okapi BM25 implementation with no dependencies."""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Sequence

_TOKEN = re.compile(r"[a-z0-9]+")

STOPWORDS = frozenset(
    """a an and are as at be but by can do does for from has have how i if in into is it
    its me my no not of on or our so than that the their them then there these they this
    to was we were what when where which who why will with you your""".split()
)


def _normalize(token: str) -> str:
    # Light plural folding so "chunks" matches "chunk" without a stemmer.
    if len(token) > 3 and token.endswith("s") and not token.endswith("ss"):
        return token[:-1]
    return token


def tokenize(text: str) -> list[str]:
    return [_normalize(t) for t in _TOKEN.findall(text.lower()) if t not in STOPWORDS]


class BM25:
    def __init__(self, corpus: Sequence[Sequence[str]], k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.term_freqs = [Counter(doc) for doc in corpus]
        self.lengths = [len(doc) for doc in corpus]
        self.avg_length = sum(self.lengths) / len(corpus) if corpus else 0.0
        doc_freq: Counter[str] = Counter()
        for tf in self.term_freqs:
            doc_freq.update(tf.keys())
        n = len(corpus)
        # The "+1" variant keeps idf positive for terms that appear in most documents.
        self.idf = {
            term: math.log(1 + (n - df + 0.5) / (df + 0.5)) for term, df in doc_freq.items()
        }

    def __len__(self) -> int:
        return len(self.term_freqs)

    def scores(self, query: Sequence[str]) -> list[float]:
        results = [0.0] * len(self.term_freqs)
        terms = set(query)
        for i, tf in enumerate(self.term_freqs):
            norm = self.k1 * (1 - self.b + self.b * self.lengths[i] / (self.avg_length or 1.0))
            total = 0.0
            for term in terms:
                freq = tf.get(term)
                if freq:
                    total += self.idf[term] * freq * (self.k1 + 1) / (freq + norm)
            results[i] = total
        return results

    def top(self, query: Sequence[str], k: int) -> list[tuple[int, float]]:
        """Indexes and scores of the k best matches, best first. Zero scores are dropped."""
        ranked = sorted(enumerate(self.scores(query)), key=lambda item: (-item[1], item[0]))
        return [(i, s) for i, s in ranked[:k] if s > 0]
