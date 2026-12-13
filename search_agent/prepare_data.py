"""Build the Halo training dataset (JSONL) from the MuSiQue training questions.

Each row is one question = one GRPO group. As in the v2 pipeline (train_v2.md), every row
carries its own objective (drawn from ndcg:1, f2:1, recall@k:1) and its own system-prompt
variant (one of the 36 PROMPT_VARIANTS), so all rollouts of a group share both. Questions are
drawn with hop-balancing weights so the hop mix matches the validation set.

    python -m search_agent.prepare_data --data-root data --out /path/to/search_train --rows 9600
"""

from __future__ import annotations

import argparse
import json
import pathlib
import random
from collections import Counter

from agent.harness import draw_prompt_variant
from reward.objectives import objective_for, parse_mix

MIX = "ndcg:1,f2:1,recall@k:1"


def hops(q: dict) -> int:
    return q.get("n_hops") or len(q.get("target_docs", [])) or 1


def load(path: pathlib.Path) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", required=True)
    p.add_argument("--corpus", default="musique_full")
    p.add_argument("--out", required=True)
    p.add_argument("--rows", type=int, default=9600, help="steps x questions per step")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()

    base = pathlib.Path(a.data_root) / a.corpus
    train = load(base / "questions_train.jsonl")
    val = load(base / "questions_validation.jsonl")
    val_q = {q["question"].strip().lower() for q in val}
    train = [q for q in train if q["question"].strip().lower() not in val_q]

    target = Counter(hops(q) for q in val)
    have = Counter(hops(q) for q in train)
    w = {h: (target.get(h, 0) / len(val)) / (have[h] / len(train)) for h in have}

    rng = random.Random(a.seed)
    mix = parse_mix(MIX)
    # distinct questions while the pool lasts, then a new pass
    rows: list[dict] = []
    while len(rows) < a.rows:
        pool = list(train)
        keys = [rng.random() ** (1.0 / max(w[hops(q)], 1e-9)) for q in pool]  # weighted order (A-ES)
        order = [q for _, q in sorted(zip(keys, pool), key=lambda t: -t[0])]
        for q in order[: a.rows - len(rows)]:
            i = len(rows)
            rows.append({
                "prompt": q["question"],
                "answer": q.get("answer", ""),
                "qid": q["qid"],
                "target_docs": q["target_docs"],
                "n_hops": hops(q),
                "objective": objective_for(q, mix, rng),
                "prompt_variant": draw_prompt_variant(random.Random(f"prompt-{a.seed}-{i}-{q['qid']}")),
            })

    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "train.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"{len(rows)} rows -> {out / 'train.jsonl'}")
    print("hops:", dict(sorted(Counter(r["n_hops"] for r in rows).items())))
    print("objectives:", dict(Counter(r["objective"] for r in rows).most_common()))


if __name__ == "__main__":
    main()
