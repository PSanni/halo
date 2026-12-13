"""
Composite reward used during GRPO training.

  R = max(0, 1 - L / L_max) * ndcg_weight * score(objective, ranked_ids, T_q)
    + format_weight * format_reward(raw_output)
    + length_penalty(n_reported, |T_q|)            # NDCG objective only

The latency factor is SID-2's (§3.3): only the positive retrieval score is
discounted by the episode's modelled latency L (reward/latency.py); penalties are
not, so giving up early on a hard question never pays. Without L_max (stage 1 of
training, or eval) the factor is 1.

The objective is sampled per training row (reward/objectives.py): NDCG, F1 or
Recall@k. The length penalty only applies to NDCG, which does not otherwise
punish padding the list; F1 already punishes extra documents, and Recall@k
ignores everything after the top k by definition.

Weights are configurable so ablations are easy. `ndcg` in the result is always
NDCG (for logging and comparison across objectives); `score` is the objective's.
"""

from __future__ import annotations

from dataclasses import dataclass

from reward.ndcg import ndcg
from reward.format_reward import format_reward, parse_ranked_ids
from reward.length_penalty import length_penalty
from reward.objectives import score as objective_score
from reward.latency import latency_factor


@dataclass
class RewardWeights:
    ndcg_weight: float = 1.0       # weight of the objective's score
    format_weight: float = 0.1
    format_requires_report: bool = False   # no format point for an episode that reports nothing
    length_alpha: float = 0.3
    length_tolerance: float = 1.5


@dataclass
class RewardResult:
    total: float
    ndcg: float
    format: float
    length: float
    ranked_ids: list[str]
    n_reported: int
    objective: str = "ndcg"
    score: float = 0.0             # the objective's value
    latency_s: float | None = None
    latency_factor: float = 1.0


def compute_reward(
    raw_output: str,
    target_docs: set[str],
    weights: RewardWeights | None = None,
    objective: str = "ndcg",
    latency_s: float | None = None,
    latency_max: float | None = None,
) -> RewardResult:
    w = weights or RewardWeights()

    fmt = format_reward(raw_output)
    ranked_ids = parse_ranked_ids(raw_output) or []
    if w.format_requires_report and not ranked_ids:
        fmt = 0.0

    ndcg_score = ndcg(ranked_ids, target_docs)
    obj = objective_score(objective, ranked_ids, target_docs)
    lp = 0.0
    if objective == "ndcg":
        lp = length_penalty(
            n_reported=len(ranked_ids),
            true_size=len(target_docs),
            alpha=w.length_alpha,
            tolerance=w.length_tolerance,
        )

    factor = latency_factor(latency_s, latency_max) if latency_s is not None else 1.0
    total = factor * w.ndcg_weight * obj + w.format_weight * fmt + lp

    return RewardResult(
        total=total,
        ndcg=ndcg_score,
        format=fmt,
        length=lp,
        ranked_ids=ranked_ids,
        n_reported=len(ranked_ids),
        objective=objective,
        score=obj,
        latency_s=latency_s,
        latency_factor=factor,
    )
