"""
Binary NDCG implementation for agentic retrieval.

Key invariants (from §6.3 of the spec):
  ndcg(["A","X","S","B"], {"S","A","B"}) == 0.906   (rounded to 3 dp)
  ndcg(["A","S","B"],     {"S","A","B"}) == 1.000
  ndcg([],                {"S","A","B"}) == 0.000
"""

from __future__ import annotations

import math
from typing import Sequence


def dcg(ranked_ids: Sequence[str], target_set: set[str]) -> float:
    """Discounted Cumulative Gain (binary relevance)."""
    total = 0.0
    seen: set[str] = set()
    for i, doc_id in enumerate(ranked_ids):
        if doc_id in seen:
            continue  # dedup: duplicate occupies a wasted slot
        seen.add(doc_id)
        if doc_id in target_set:
            total += 1.0 / math.log2(i + 2)  # position is 1-indexed: log2(i+1+1)
    return total


def idcg(target_set: set[str]) -> float:
    """Ideal DCG — all targets at the top positions."""
    return sum(1.0 / math.log2(i + 2) for i in range(len(target_set)))


def ndcg(ranked_ids: Sequence[str], target_set: set[str]) -> float:
    """NDCG in [0, 1]. Returns 0.0 if target_set is empty."""
    if not target_set:
        return 0.0
    ideal = idcg(target_set)
    if ideal == 0.0:
        return 0.0
    return dcg(ranked_ids, target_set) / ideal


def recall(ranked_ids: Sequence[str], target_set: set[str]) -> float:
    if not target_set:
        return 0.0
    found = len(set(ranked_ids) & target_set)
    return found / len(target_set)


def precision(ranked_ids: Sequence[str], target_set: set[str]) -> float:
    if not ranked_ids:
        return 0.0
    relevant = sum(1 for d in ranked_ids if d in target_set)
    return relevant / len(ranked_ids)


def f1(ranked_ids: Sequence[str], target_set: set[str]) -> float:
    r = recall(ranked_ids, target_set)
    p = precision(ranked_ids, target_set)
    if r + p == 0:
        return 0.0
    return 2 * r * p / (r + p)


def fbeta(ranked_ids: Sequence[str], target_set: set[str], beta: float) -> float:
    """F-beta: recall weighs beta^2 times precision (beta 2: Harness-1's recall-leaning F)."""
    r = recall(ranked_ids, target_set)
    p = precision(ranked_ids, target_set)
    b2 = beta * beta
    if b2 * p + r == 0:
        return 0.0
    return (1 + b2) * p * r / (b2 * p + r)


def ndcg_at_k(ranked_ids: Sequence[str], target_set: set[str], k: int = 10) -> float:
    return ndcg(list(ranked_ids)[:k], target_set)
