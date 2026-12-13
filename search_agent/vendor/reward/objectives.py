"""
Retrieval objectives, sampled per training row (SID-2 §3.1, "metric steering").

Each row is scored by one objective, named to the model in the prompt, so a
single policy learns to trade precision for recall when asked:

    ndcg        rank the relevant documents first (the SID-1 objective)
    f1          report exactly the relevant documents
    f2          F-beta with beta 2: missing a relevant document costs about four
                times an extra irrelevant one (Harness-1; v2's default in place of f1)
    recall@k    get as many relevant documents as possible into the top k,
                k in {1, 2, 5, 10, 20, 50}

F1 and small-k recall reward short, precise answers (SID-2's "fast" mode);
large-k recall rewards exhaustive search.
"""

from __future__ import annotations

import random
from typing import Sequence

from reward.ndcg import f1, fbeta, ndcg, recall

RECALL_KS = (1, 2, 5, 10, 20, 50)
OBJECTIVES = ("ndcg", "f1", "f2") + tuple(f"recall@{k}" for k in RECALL_KS)

# R1's mix: one third each for NDCG, F1 and the recall@k family (v2 trains with f2 for f1,
# see TrainConfig.objectives and train_v2.md)
DEFAULT_OBJECTIVE_MIX = "ndcg:1,f1:1,recall@k:1"


def _dedup(ids: Sequence[str]) -> list[str]:
    return list(dict.fromkeys(ids))


def check(objective: str) -> str:
    if objective not in OBJECTIVES:
        raise ValueError(f"unknown objective {objective!r}; expected one of {OBJECTIVES}")
    return objective


def score(objective: str, ranked_ids: Sequence[str], targets: set[str]) -> float:
    """The objective's value in [0, 1] for one reported ranking."""
    check(objective)
    if objective == "ndcg":
        return ndcg(ranked_ids, targets)
    if objective == "f1":
        return f1(_dedup(ranked_ids), targets)
    if objective == "f2":
        return fbeta(_dedup(ranked_ids), targets, 2.0)
    k = int(objective.split("@")[1])
    return recall(_dedup(ranked_ids)[:k], targets)


def prompt_line(objective: str) -> str:
    """How the objective is described to the model (appended to the question)."""
    check(objective)
    if objective == "ndcg":
        return ("Objective: NDCG. Rank the relevant documents first; their order "
                "matters most, and irrelevant documents above them cost you.")
    if objective == "f1":
        return ("Objective: F1. Report exactly the relevant documents: every missing "
                "relevant document and every extra irrelevant one lowers your score. "
                "Order does not matter.")
    if objective == "f2":
        return ("Objective: F2. Report the relevant documents. A missing relevant document "
                "costs about four times as much as an extra irrelevant one. Order does not matter.")
    k = int(objective.split("@")[1])
    tail = "Only your first id counts." if k == 1 else f"Only your first {k} ids count."
    return (f"Objective: Recall@{k}. Get as many relevant documents as you can into the "
            f"top {k} of your ranking; irrelevant ones are not penalised. {tail}")


def user_message(question: str, objective: str, effort: str | None = None,
                 budget_s: float | None = None) -> str:
    msg = f"Question: {question}\n\n{prompt_line(objective)}"
    if effort:
        from reward.effort import prompt_line as effort_line
        msg += "\n" + effort_line(effort, budget_s)
    return msg


def parse_mix(spec: str | dict) -> dict[str, float]:
    """'ndcg:1,f1:1,recall@k:1' -> normalised {objective: probability}.
    'recall@k' spreads its weight evenly over every k in RECALL_KS; a bare
    objective name ('f1') means that objective only."""
    if isinstance(spec, str):
        parts = [p.strip() for p in spec.split(",") if p.strip()]
        spec = {}
        for p in parts:
            name, _, w = p.partition(":")
            spec[name.strip()] = float(w) if w else 1.0
    out: dict[str, float] = {}
    for name, w in spec.items():
        if w < 0:
            raise ValueError(f"negative weight for {name}")
        if name == "recall@k":
            for k in RECALL_KS:
                out[f"recall@{k}"] = out.get(f"recall@{k}", 0.0) + w / len(RECALL_KS)
        else:
            out[check(name)] = out.get(name, 0.0) + w
    total = sum(out.values())
    if total <= 0:
        raise ValueError(f"objective mix {spec} has no weight")
    return {k: v / total for k, v in out.items()}


def sample(mix: dict[str, float], rng: random.Random) -> str:
    return rng.choices(list(mix), weights=list(mix.values()))[0]


def objective_for(row: dict, mix: dict[str, float], rng: random.Random) -> str:
    """A row's own 'objective' field wins (e.g. findall rows); else sample one."""
    return check(row["objective"]) if row.get("objective") else sample(mix, rng)
