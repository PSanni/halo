"""
Reasoning-effort levels (SID-2 §3.2).

Each training row samples an effort level; the prompt names it, and in the
latency stage of training the reward is discounted by max(0, 1 - L / L_max) with
the level's own budget L_max (seconds of modelled latency, reward/latency.py).

SID-2 found that effort prompts alone barely change behaviour and that training all
levels in one run interferes; it trained one expert per level and distilled them.
Here a single run can use a mix (--efforts low:1,medium:1,high:1) or one level per
run (--efforts high), which with LoRA gives cheap per-level experts.

Default budgets are starting points for Qwen3-4B on an H100 NVL at 8 concurrent
queries; calibrate them from the `latency_s` distribution logged in stage 1
(e.g. low ~ p25, medium ~ p50, high ~ p90) before turning the latency stage on.
"""

from __future__ import annotations

import random

EFFORTS = ("low", "medium", "high")
DEFAULT_BUDGETS = {"low": 2.0, "medium": 4.0, "high": 8.0}   # seconds

_HINTS = {
    "low": "Be fast: use few turns and short searches, and report as soon as you can.",
    "medium": "Balance speed and thoroughness.",
    "high": "Be thorough: take the turns you need to find every relevant document.",
}


def check(effort: str) -> str:
    if effort not in EFFORTS:
        raise ValueError(f"unknown effort {effort!r}; expected one of {EFFORTS}")
    return effort


def prompt_line(effort: str, budget_s: float | None = None) -> str:
    check(effort)
    budget = f" Aim for about {budget_s:g} seconds of model time." if budget_s else ""
    return f"Effort: {effort}. {_HINTS[effort]}{budget}"


def parse_mix(spec: str | None) -> dict[str, float] | None:
    """'low:1,medium:1,high:1' or 'high' -> normalised weights; '' / None -> None."""
    if not spec:
        return None
    out: dict[str, float] = {}
    for part in (p.strip() for p in spec.split(",") if p.strip()):
        name, _, w = part.partition(":")
        out[check(name.strip())] = out.get(name.strip(), 0.0) + (float(w) if w else 1.0)
    total = sum(out.values())
    if total <= 0:
        raise ValueError(f"effort mix {spec!r} has no weight")
    return {k: v / total for k, v in out.items()}


def parse_budgets(spec: str | None) -> dict[str, float]:
    """'low:2,medium:4,high:8' -> budgets (missing levels keep the defaults)."""
    budgets = dict(DEFAULT_BUDGETS)
    for part in (p.strip() for p in (spec or "").split(",") if p.strip()):
        name, _, v = part.partition(":")
        budgets[check(name.strip())] = float(v)
    return budgets


def effort_for(row: dict, mix: dict[str, float] | None, rng: random.Random) -> str | None:
    if row.get("effort"):
        return check(row["effort"])
    if not mix:
        return None
    return rng.choices(list(mix), weights=list(mix.values()))[0]
