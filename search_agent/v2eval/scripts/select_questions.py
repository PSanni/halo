"""L3 difficulty selection for the v2 run (train_v2.md section 5b).

Reads the training questions and two (or more) solver runs of `scripts/evaluate_agent.py --out`
over them (B 290, T 1.0, NDCG; see scripts/l3_solver.sh), and drops a question only if every
solver run scored NDCG >= the threshold (too easy: its GRPO groups would mostly be flat). Questions
the solver missed are kept: with two tries a zero is mostly chance, and dynamic sampling still drops
flat groups in training. Hop balancing happens later, in the driver.

Usage:
  python scripts/select_questions.py data/musique_full/questions_train.jsonl \
      data/musique_full/questions_train_v2.jsonl eval_outputs/l3-solver-b290-a.jsonl eval_outputs/l3-solver-b290-b.jsonl
"""

from __future__ import annotations

import argparse
import collections
import json
import pathlib
import sys


def load_scores(paths: list[str]) -> list[dict[str, float]]:
    """One {qid: ndcg} per solver run."""
    runs = []
    for p in paths:
        with open(p) as f:
            runs.append({r["qid"]: float(r["ndcg"]) for r in map(json.loads, f) if r.get("qid")})
    return runs


def select(questions: list[dict], runs: list[dict[str, float]], threshold: float = 0.9
           ) -> tuple[list[dict], dict]:
    """(kept questions, summary). A question missing from any run is kept and counted."""
    if len(runs) < 2:
        raise ValueError("need at least two solver runs")
    kept, stats = [], collections.Counter()
    by_hop = collections.defaultdict(collections.Counter)
    for q in questions:
        hop = q.get("n_hops") or len(q.get("target_docs", []))
        scores = [r.get(q["qid"]) for r in runs]
        if any(s is None for s in scores):
            stats["missing_score"] += 1
            by_hop[hop]["kept"] += 1
            kept.append(q)
            continue
        if all(s >= threshold for s in scores):
            stats["dropped_easy"] += 1
            by_hop[hop]["dropped"] += 1
            continue
        stats["all_zero_kept"] += all(s == 0 for s in scores)
        by_hop[hop]["kept"] += 1
        kept.append(q)
    summary = {"questions": len(questions), "kept": len(kept), "threshold": threshold,
               "runs": len(runs), **stats,
               "by_hop": {h: dict(c) for h, c in sorted(by_hop.items())}}
    return kept, summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("questions")
    ap.add_argument("out", help="new questions file (refuses to overwrite)")
    ap.add_argument("solver_runs", nargs="+", help="evaluate_agent --out files, one per solver run")
    ap.add_argument("--threshold", type=float, default=0.9)
    args = ap.parse_args()
    out = pathlib.Path(args.out)
    log = out.with_suffix(".selection.json")
    for p in (out, log):
        if p.exists():
            sys.exit(f"refusing to overwrite {p}")
    with open(args.questions) as f:
        questions = [json.loads(l) for l in f]
    kept, summary = select(questions, load_scores(args.solver_runs), args.threshold)
    summary.update(source=args.questions, solver_runs=args.solver_runs)
    with open(out, "w") as f:
        for q in kept:
            f.write(json.dumps(q) + "\n")
    with open(log, "w") as f:
        json.dump(summary, f, indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
