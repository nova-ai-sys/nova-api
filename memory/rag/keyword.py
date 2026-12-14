"""Keyword (BM25) search over the knowledge base's chunks.

Embeddings find passages that *mean* the same as the query; they are poor at
exact tokens -- an invoice number, a surname, "RFC 8615", a product code --
which is often precisely what someone searches their own documents for. BM25
is the other half. Pure Python on purpose: a personal knowledge base holds
thousands of chunks, not millions, and an index rebuilt in memory when the
collection changes is simpler than another dependency.
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter

_TOKEN = re.compile(r"\w+", re.UNICODE)

# Words too common to say anything about relevance, English and Spanish.
_STOPWORDS = frozenset(
    "a an and are as at be by for from has have in is it its of on or that the "
    "this to was were will with what which who how when where do does i you my "
    "el la los las un una unos unas y o de del al en con por para que es son "
    "se su sus lo le les mi me te como qué cuál cuándo dónde".split()
)


def _fold(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text.lower())
    return "".join(c for c in decomposed if not unicodedata.combining(c))


_FOLDED_STOPWORDS = frozenset(_fold(w) for w in _STOPWORDS)


def tokenize(text: str) -> list[str]:
    """Lower-case, accent-folded word tokens without stopwords."""
    return [t for t in _TOKEN.findall(_fold(text)) if t not in _FOLDED_STOPWORDS and len(t) > 1]


class BM25Index:
    """Okapi BM25 over a fixed list of documents."""

    def __init__(self, ids: list[str], texts: list[str], k1: float = 1.5, b: float = 0.75):
        self.ids = ids
        self.k1, self.b = k1, b
        self._tf = [Counter(tokenize(t)) for t in texts]
        self._len = [sum(tf.values()) for tf in self._tf]
        self._avg = (sum(self._len) / len(self._len)) if self._len else 0.0
        df: Counter[str] = Counter()
        for tf in self._tf:
            df.update(tf.keys())
        n = len(texts)
        self._idf = {term: math.log(1 + (n - d + 0.5) / (d + 0.5)) for term, d in df.items()}

    def search(self, query: str, k: int = 10, min_coverage: float = 0.0) -> list[tuple[str, float]]:
        """Top ``k`` documents by BM25.

        ``min_coverage`` keeps only documents that contain *more* than that
        share of the query's distinct terms: one shared common word is not a match
        worth putting in front of the model unasked.
        """
        query_terms = set(tokenize(query))
        terms = [t for t in query_terms if t in self._idf]
        if not terms:
            return []
        scores: list[tuple[str, float]] = []
        for doc_id, tf, length in zip(self.ids, self._tf, self._len):
            if min_coverage and sum(1 for t in query_terms if t in tf) <= min_coverage * len(query_terms):
                continue
            score = 0.0
            for term in terms:
                f = tf.get(term)
                if not f:
                    continue
                norm = f + self.k1 * (1 - self.b + self.b * length / (self._avg or 1))
                score += self._idf[term] * f * (self.k1 + 1) / norm
            if score > 0:
                scores.append((doc_id, score))
        scores.sort(key=lambda item: item[1], reverse=True)
        return scores[:k]


def reciprocal_rank_fusion(rankings: list[list[str]], k: int = 60) -> list[str]:
    """Merge several ranked id lists; ids ranked high anywhere rise to the top.

    RRF needs no score calibration between BM25 and cosine distance, which is
    exactly the problem with averaging them.
    """
    fused: Counter[str] = Counter()
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking):
            fused[doc_id] += 1.0 / (k + rank + 1)
    return [doc_id for doc_id, _ in fused.most_common()]
