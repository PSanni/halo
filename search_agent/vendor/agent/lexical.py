"""
BM25 lexical index for the v2 harness's lexical_search tool.

A plain inverted index in numpy (no extra dependency): unigram terms, the same
tokenizer as the snippet scorer, Okapi BM25 with k1 = 1.2 and b = 0.75.
Searching accumulates scores only over the postings of the query's terms, so a
query costs roughly the size of those postings, not the size of the corpus.
"""

from __future__ import annotations

import re
from collections import Counter
from typing import Sequence

import numpy as np

_TOKEN_RE = re.compile(r"\w+")


def tokenize(text: str) -> list[str]:
    return [m.group(0).lower() for m in _TOKEN_RE.finditer(text)]


class BM25Index:
    def __init__(self, texts: Sequence[str], k1: float = 1.2, b: float = 0.75) -> None:
        vocab: dict[str, int] = {}
        term_ids, doc_ids, tfs = [], [], []
        doc_len = np.zeros(len(texts), dtype=np.float32)
        for d, text in enumerate(texts):
            counts = Counter(tokenize(text))
            doc_len[d] = sum(counts.values())
            for term, tf in counts.items():
                term_ids.append(vocab.setdefault(term, len(vocab)))
                doc_ids.append(d)
                tfs.append(tf)

        term_ids = np.asarray(term_ids, dtype=np.int32)
        order = np.argsort(term_ids, kind="stable")
        self._docs = np.asarray(doc_ids, dtype=np.int32)[order]
        self._tfs = np.asarray(tfs, dtype=np.float32)[order]
        counts = np.bincount(term_ids, minlength=len(vocab))
        self._indptr = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)

        n = max(len(texts), 1)
        self._idf = np.log(1.0 + (n - counts + 0.5) / (counts + 0.5)).astype(np.float32)
        avgdl = float(doc_len.mean()) if len(texts) else 1.0
        self._norm = (k1 * (1.0 - b + b * doc_len / max(avgdl, 1e-9))).astype(np.float32)
        self.k1 = k1
        self.vocab = vocab
        self.n_docs = len(texts)

    def search(self, query: str, k: int, mask: np.ndarray | None = None) -> list[tuple[int, float]]:
        """Top-k (row, score) by BM25. mask (bool per row) restricts the candidates.
        Rows with no query term never match, so fewer than k may come back."""
        scores = np.zeros(self.n_docs, dtype=np.float32)
        matched = np.zeros(self.n_docs, dtype=bool)
        for term in set(tokenize(query)):
            t = self.vocab.get(term)
            if t is None:
                continue
            lo, hi = self._indptr[t], self._indptr[t + 1]
            docs, tf = self._docs[lo:hi], self._tfs[lo:hi]
            scores[docs] += self._idf[t] * tf * (self.k1 + 1) / (tf + self._norm[docs])
            matched[docs] = True
        if mask is not None:
            matched &= mask
        cand = np.flatnonzero(matched)
        if cand.size == 0:
            return []
        if cand.size > k:
            cand = cand[np.argpartition(-scores[cand], k - 1)[:k]]
        cand = cand[np.argsort(-scores[cand], kind="stable")]
        return [(int(r), float(scores[r])) for r in cand]
