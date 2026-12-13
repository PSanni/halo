"""Retrieval-episode service: runs the v2 search harness (agent/harness.py) and its reward
(reward/composite.py) unchanged, behind a small JSON-over-HTTP API.

Halo's environment actors are separate Ray processes. Loading the corpus, the BM25 indexes,
the FAISS index and the embedder in every actor would cost GBs each, so one process holds them
and the actors call it (search_agent/env.py).

    POST /new    {question, objective, prompt_variant, max_turns}  -> {eid, system_prompt, user_message}
    POST /step   {eid, text, truncated}                             -> {out: str | null}
    POST /grade  {eid, target_docs, objective}                      -> {total, score, ndcg, format, length, stats, found_per_turn}
    POST /drop   {eid}                                              -> {}
    GET  /health                                                    -> {ok, episodes}

Run: python -m search_agent.service --data-root /data --corpus musique_full --port 8765
"""

from __future__ import annotations

import argparse
import itertools
import json
import pathlib
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from agent.harness import Harness
from agent.obfuscation import Obfuscator
from agent.tools import ToolRegistry
from reward.composite import RewardWeights, compute_reward
from reward.objectives import user_message

# v2 settings (train_v2.md section 5, train/config.py defaults)
WEIGHTS = RewardWeights(ndcg_weight=1.0, format_weight=0.1, format_requires_report=True,
                        length_alpha=0.3, length_tolerance=1.5)


def _doc_ids(data_root: pathlib.Path, corpus: str) -> list[str]:
    path = data_root / corpus / "texts.jsonl"
    if not path.exists():
        path = data_root / corpus / "docs.jsonl"
    with open(path) as f:
        return [json.loads(line)["doc_id"] for line in f if line.strip()]


def build_harness(data_root: pathlib.Path, corpus: str, max_seq_length: int = 16384,
                  max_completion_tokens: int = 2048) -> Harness:
    obfuscator = Obfuscator(data_root / corpus / "id_salt.json", real_ids=_doc_ids(data_root, corpus))
    registry = ToolRegistry(corpus=corpus, data_root=data_root, obfuscator=obfuscator)
    harness = Harness.for_corpora(registry, tool_mix="both:1",
                                  max_context_chars=3 * (max_seq_length - max_completion_tokens))
    harness.retry_truncated = False      # v2: B off
    harness.report_only_last_turn = True  # v2: F on
    harness.report_line = True            # v2: report-every-document line
    return harness


class Episodes:
    def __init__(self, harness: Harness) -> None:
        self.harness = harness
        self._eps: dict[str, object] = {}
        self._shown: dict[str, list[set[str]]] = {}  # per step: every document shown so far (real ids)
        self._ids = itertools.count()
        self._lock = threading.Lock()

    def new(self, req: dict) -> dict:
        ep = self.harness.new_episode(max_turns=int(req.get("max_turns", 10)),
                                      prompt_variant=req.get("prompt_variant") or None)
        with self._lock:
            eid = str(next(self._ids))
            self._eps[eid] = ep
            self._shown[eid] = []
        objective = req.get("objective", "ndcg")
        return {"eid": eid, "system_prompt": ep.system_prompt,
                "user_message": user_message(req["question"], objective)}

    def step(self, req: dict) -> dict:
        ep = self._eps[req["eid"]]
        out = ep.step(req.get("text", ""), truncated=bool(req.get("truncated")))
        self._shown[req["eid"]].append(ep.seen_real_ids())
        return {"out": out}

    def grade(self, req: dict) -> dict:
        ep = self._eps[req["eid"]]
        targets = set(req["target_docs"])
        real = ep.to_real(ep.reported_ids_fake)
        rr = compute_reward(json.dumps({"ranked_ids": real}), targets, weights=WEIGHTS,
                            objective=req.get("objective", "ndcg"))
        shown = [0] + [len(s & targets) for s in self._shown[req["eid"]]]
        limits = [c["args"]["limit"] for c in ep.tool_log if "limit" in c["args"]]
        return {"found_per_turn": [b - a for a, b in zip(shown, shown[1:])],
                "total": rr.total, "score": rr.score, "ndcg": rr.ndcg,
                "format": WEIGHTS.format_weight * rr.format, "length": rr.length,
                "stats": {**ep.stats(), **ep.target_stats(targets),
                          **({"search_limit": sum(limits) / len(limits)} if limits else {})}}

    def drop(self, req: dict) -> dict:
        with self._lock:
            self._eps.pop(req["eid"], None)
            self._shown.pop(req["eid"], None)
        return {}


def serve(episodes: Episodes, host: str, port: int) -> None:
    routes = {"/new": episodes.new, "/step": episodes.step, "/grade": episodes.grade,
              "/drop": episodes.drop}

    class Handler(BaseHTTPRequestHandler):
        def _send(self, code: int, body: dict) -> None:
            data = json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):  # noqa: N802
            if self.path == "/health":
                self._send(200, {"ok": True, "episodes": len(episodes._eps)})
            else:
                self._send(404, {"error": "not found"})

        def do_POST(self):  # noqa: N802
            fn = routes.get(self.path)
            if fn is None:
                return self._send(404, {"error": "not found"})
            try:
                req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
                self._send(200, fn(req))
            except KeyError as e:
                self._send(404, {"error": f"unknown episode or field: {e}"})
            except Exception as e:  # report, keep serving
                self._send(500, {"error": f"{type(e).__name__}: {e}"})

        def log_message(self, *args):  # quiet
            pass

    server = ThreadingHTTPServer((host, port), Handler)
    server.daemon_threads = True
    print(f"search service on {host}:{port}", flush=True)
    server.serve_forever()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", required=True)
    p.add_argument("--corpus", default="musique_full")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8765)
    a = p.parse_args()
    serve(Episodes(build_harness(pathlib.Path(a.data_root), a.corpus)), a.host, a.port)


if __name__ == "__main__":
    main()
