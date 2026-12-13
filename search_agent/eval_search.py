"""Score a served model on the search-agent eval with Halo's own eval loop (scripts/environments/inference/eval_env.py).

The eval: 769 MuSiQue validation questions (none in the training data), the corpus the model trained on, objective
NDCG of the reported document list, temperature 0.7, 2,048 tokens per turn, 10 harness turns, 16,384-token context.

Serve the model first, as Halo's docs serve a rollout model (docker-compose.vllm.yml, the public vLLM image), under the
name the --model flag gives, with --max-model-len 16384. Then, in the Halo image, from the root of the checkout:

    python search_agent/eval_search.py --base_url http://localhost:8000/v1 --model search --seed 0 --out /tmp/eval-s0

It downloads the eval data (--data, a HuggingFace dataset or a local folder), starts the retrieval service
(search_agent/service.py) and runs eval_env.py with the training config, so the episodes run through the same
environment, harness and grader as training. It writes summary.json: mean NDCG (the headline) and mean reward.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import statistics
import subprocess
import sys
import time
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parent.parent
VENDOR = ROOT / "search_agent" / "vendor"
sys.path[:0] = [str(ROOT), str(VENDOR)]

TRAINING_CONFIG = "search_agent/grpo_search_qwen3_4b_full.yaml"
QUESTIONS = "eval/musique_769.jsonl"
SERVICE = "http://127.0.0.1:8765"


def fetch_data(data: str, out: pathlib.Path) -> pathlib.Path:
    if pathlib.Path(data).is_dir():
        return pathlib.Path(data)
    from huggingface_hub import snapshot_download

    return pathlib.Path(snapshot_download(data, repo_type="dataset", local_dir=out / "data",
                                          allow_patterns=["musique_full/*", "eval/*"]))


def start_service(data_root: pathlib.Path, log: pathlib.Path) -> subprocess.Popen:
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(ROOT), str(VENDOR), os.environ.get("PYTHONPATH", "")])}
    proc = subprocess.Popen([sys.executable, "-m", "search_agent.service", "--data-root", str(data_root),
                             "--corpus", "musique_full", "--port", "8765"],
                            cwd=ROOT, env=env, stdout=log.open("w"), stderr=subprocess.STDOUT)
    for _ in range(900):  # loading the index and the embedder takes a minute or two
        if proc.poll() is not None:
            raise SystemExit(f"retrieval service exited (code {proc.returncode}); see {log}")
        try:
            with urllib.request.urlopen(SERVICE + "/health", timeout=5) as r:
                if json.loads(r.read()).get("ok"):
                    return proc
        except OSError:
            time.sleep(2)
    proc.terminate()
    raise SystemExit(f"retrieval service not healthy after 30 min; see {log}")


def summarize(trajectories: pathlib.Path) -> dict:
    eps = [r for r in map(json.loads, trajectories.open()) if r.get("type") == "episode"]
    grades = [r["info"].get("search_grade") for r in eps if r.get("info")]
    ndcg = [g["ndcg"] for g in grades if g]
    return {"n_episodes": len(eps), "n_graded": len(ndcg),
            "generation_errors": sum(bool(r.get("generation_error")) for r in eps),
            "ndcg": round(sum(ndcg) / len(eps), 4) if eps else None,  # an ungraded episode counts as 0
            "reward": round(statistics.mean(r["total_reward"] for r in eps), 4) if eps else None}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--base_url", default="http://localhost:8000/v1")
    p.add_argument("--model", default="search", help="the served model name")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True, help="output folder, outside the repository")
    p.add_argument("--data", required=True, help="HuggingFace dataset id of the eval data, or a local copy of it")
    p.add_argument("--limit", type=int, default=0, help="score the first N questions only (0 = all)")
    p.add_argument("--questions", default=QUESTIONS, help="question file inside --data")
    p.add_argument("--max_workers", type=int, default=64)
    a = p.parse_args()

    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    data = fetch_data(a.data, out)
    service = start_service(data, out / "service.log")
    try:
        import search_agent.env  # noqa: F401  registers environment_type "search_agent"
        from scripts.environments.inference import eval_env

        sys.argv = ["eval_env.py", "--training_config", str(ROOT / TRAINING_CONFIG), "--env_type", "search_agent",
                    "--dataset", str(data / a.questions), "--prompt_field", "question", "--id_field", "qid",
                    "--context_fields", "target_docs", "--num_examples", str(a.limit),
                    "--base_url", a.base_url, "--model", a.model, "--temperature", "0.7", "--top_p", "1.0",
                    "--max_tokens", "2048", "--max_workers", str(a.max_workers), "--seed", str(a.seed),
                    "--output_path", str(out / "results.json"),
                    "--save_trajectories", str(out / "trajectories.jsonl")]
        eval_env.main()
    finally:
        service.terminate()
    summary = {"model": a.model, "seed": a.seed, **summarize(out / "trajectories.jsonl")}
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
