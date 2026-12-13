"""
Soft length penalty: penalises over-reporting (reporting many more documents
than the true |T_q|). Returns a value in [-1, 0] that is added to the reward.

Design: linear penalty once n_reported exceeds true_size * tolerance.
  penalty = -alpha * max(0, n_reported - true_size * tolerance) / true_size
Clipped to [-max_penalty, 0].
"""

from __future__ import annotations


def length_penalty(
    n_reported: int,
    true_size: int,
    tolerance: float = 1.5,
    alpha: float = 0.5,
    max_penalty: float = 1.0,
) -> float:
    if true_size == 0:
        return 0.0
    excess = max(0, n_reported - int(true_size * tolerance))
    penalty = -alpha * excess / true_size
    return max(-max_penalty, penalty)
