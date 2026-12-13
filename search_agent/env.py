"""Halo environment for the agentic-retrieval task: find every document needed to answer a
multi-hop question and report them as a ranked list.

The episode logic (tools, per-episode ids, snippets, turn counter, last-turn rule) and the reward
live in the retrieval service (search_agent/service.py), which runs the project's v2 harness. This
class only relays turns: the model writes tool calls as text (the harness's text protocol), and the
tool results come back as a user turn.

Reward = objective score in [0, 1] (NDCG, F2 or Recall@k, drawn per row) + shaping:
format (0.1 for a valid report) and length (NDCG rows: padding penalty).
"""

from __future__ import annotations

import json
import time
import urllib.request
from typing import Any

from halo.environments.environment_base import EnvironmentBase
from halo.environments.episodes.episode_keys import (
    COMPLETED_KEY,
    CONTEXT_KEY,
    EPISODE_INVALID_KEY,
    EPISODE_INVALID_REASON_KEY,
)
from halo.environments.episodes.episode_scoring import EpisodeGrade
from halo.environments.episodes.messages import Message, StepOutcome, Trajectory
from halo.environments.registry import register_environment
from halo.inference.response import ENGINE_CUT_FINISH_REASONS

_EID = "search_eid"
_GRADE = "search_grade"
_STAT_KEYS = ("n_turns", "n_tool_calls", "n_search", "n_read", "calls_per_turn", "reported",
              "ended_by_turns", "ended_by_context", "ended_by_no_call", "malformed_turns",
              "target_seen", "target_reported", "target_dropped", "search_limit")


class SearchAgentEnvironment(EnvironmentBase):
    # The harness ends the episode itself (10 turns + one last-turn retry); this cap only guards it.
    DEFAULT_MAX_TURNS = 12
    requires_answer = False
    SHAPING_COMPONENTS = ("format", "length")

    def __init__(self, service_url: str = "http://127.0.0.1:8765", harness_max_turns: int = 10,
                 **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.service_url = service_url.rstrip("/")
        self.harness_max_turns = harness_max_turns

    # ---- service ----
    def _call(self, path: str, body: dict, retries: int = 3) -> dict:
        data = json.dumps(body).encode()
        for attempt in range(retries + 1):
            try:
                req = urllib.request.Request(self.service_url + path, data=data,
                                             headers={"Content-Type": "application/json"})
                with urllib.request.urlopen(req, timeout=120) as r:
                    return json.loads(r.read())
            except Exception:
                if attempt == retries:
                    raise
                time.sleep(1.0 * (attempt + 1))
        raise RuntimeError("unreachable")

    def verify_backend(self) -> None:
        super().verify_backend()
        with urllib.request.urlopen(self.service_url + "/health", timeout=10) as r:
            if json.loads(r.read()).get("ok") is not True:
                raise RuntimeError(f"search service at {self.service_url} is not healthy")

    # ---- episode ----
    def _reset_single(self, prompt: str | list[dict[str, str]], context: dict[str, Any] | None = None) -> Trajectory:
        ctx = context or {}
        question = prompt if isinstance(prompt, str) else prompt[-1]["content"]
        r = self._call("/new", {"question": question, "objective": ctx.get("objective", "ndcg"),
                                "prompt_variant": ctx.get("prompt_variant"),
                                "max_turns": self.harness_max_turns})
        return self._init_trajectory(r["user_message"], context, system_prompt=r["system_prompt"],
                                     extra_info={_EID: r["eid"]})

    def _step_single(self, trajectory: Trajectory, action: str, context: dict[str, Any] | None = None) -> StepOutcome:
        ctx = context or {}
        truncated = ctx.get("finish_reason") in ENGINE_CUT_FINISH_REASONS
        out = self._call("/step", {"eid": trajectory.info[_EID], "text": action or "",
                                   "truncated": truncated})["out"]
        if out is None:
            trajectory.info[COMPLETED_KEY] = True
            return StepOutcome(trajectory=trajectory, reward=0.0, done=True, truncated=False, info={})
        trajectory.add_message(Message.user(out))
        return StepOutcome(trajectory=trajectory, reward=0.0, done=False, truncated=False, info={})

    def _grade_episode(self, trajectory: Trajectory, context: dict[str, Any] | None = None) -> EpisodeGrade:
        ctx = context or trajectory.info.get(CONTEXT_KEY) or {}
        try:
            g = self._call("/grade", {"eid": trajectory.info[_EID],
                                      "target_docs": list(ctx.get("target_docs") or []),
                                      "objective": ctx.get("objective", "ndcg")})
        except Exception as e:  # no signal: keep it out of the group baseline
            trajectory.info[EPISODE_INVALID_KEY] = True
            trajectory.info[EPISODE_INVALID_REASON_KEY] = f"search service grade failed: {e}"
            return EpisodeGrade(0.0)
        trajectory.info[_GRADE] = g
        return EpisodeGrade(min(max(g["score"], 0.0), 1.0),
                            shaping={"format": g["format"], "length": g["length"]})

    def rollout_metrics(self, trajectory: Trajectory) -> dict[str, float]:
        metrics = super().rollout_metrics(trajectory)
        g = trajectory.info.get(_GRADE)
        if g:
            metrics["outcome/ndcg"] = float(g["ndcg"])
            metrics["outcome/objective_score"] = float(g["score"])
            for k in _STAT_KEYS:
                if k in g["stats"]:
                    metrics[f"episode/{k}"] = float(g["stats"][k])
        return metrics

    def _release_episode(self, episode_id: int) -> None:
        trajectory = self._trajectories.get(episode_id)
        if trajectory is not None and _EID in trajectory.info:
            try:
                self._call("/drop", {"eid": trajectory.info[_EID]}, retries=0)
            except Exception:
                pass


register_environment("search_agent", lambda env_config: SearchAgentEnvironment(**env_config))
