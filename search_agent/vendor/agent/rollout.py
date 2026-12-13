"""
Multi-turn agentic rollout loop.

The model sees a system prompt describing its tools and emits a sequence of
tool calls (search / read) until it calls report(ranked_ids), which terminates
the rollout and triggers scoring.

Token-level storage: we store the exact token IDs produced by the model so the
ART training loop never has to re-tokenise a message-object representation
(avoiding the TI/TO collapse described in §12 of the spec).
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from typing import Any, Callable

from agent.tools import ToolRegistry, SearchResult
from reward.composite import compute_reward, RewardWeights, RewardResult


SYSTEM_PROMPT = """You are an agentic retrieval assistant. Your job is to find the
documents that answer a given question and return them as a ranked list.

You have three tools:
  search(query: str, k: int = 10)
    → returns a list of document excerpts with IDs.

  read(doc_id: str)
    → returns the full text of a document.

  report(ranked_ids: list[str])
    → TERMINAL ACTION. Call this when you are confident you have found all
      necessary documents. Pass the doc IDs ordered from most to least relevant.
      Format: {"ranked_ids": ["id1", "id2", ...]}

Rules:
- Do NOT guess answers from memory. You MUST retrieve documents.
- Each search/read result shows document IDs. Use those exact IDs in report().
- Call report() only once. It ends the session.
- Think step by step about what information each hop requires.
"""

TOOL_CALL_RE = re.compile(
    r'(?P<tool>search|read|report)\s*\((?P<args>.*?)\)\s*$',
    re.IGNORECASE | re.DOTALL | re.MULTILINE,
)
# fallback: any occurrence (not anchored to line end)
TOOL_CALL_RE_ANY = re.compile(
    r'(?P<tool>search|read|report)\s*\((?P<args>[^\n]*?)\)',
    re.IGNORECASE,
)
_QUOTED_RE = re.compile(r'["\']([^"\']*)["\']')
_BRACKET_RE = re.compile(r'\[.*\]', re.DOTALL)
_K_RE = re.compile(r'\bk\s*=\s*(\d+)')


@dataclass
class Turn:
    role: str   # "assistant" | "tool"
    content: str
    tool_name: str | None = None
    tool_args: dict | None = None


@dataclass
class RolloutResult:
    qid: str
    rollout_idx: int
    turns: list[Turn]
    tool_calls: list[dict]
    reported_ids_fake: list[str]
    reported_ids_real: list[str]
    reward: RewardResult
    n_turns: int
    n_tool_calls: int
    token_ids: list[int] = field(default_factory=list)  # TI/TO-safe token storage
    harness_stats: dict = field(default_factory=dict)  # v2 only: Episode.stats()


def _extract_id_list(args_str: str) -> list[str]:
    """Parse a report() arg into a list of doc-id strings.

    Handles:  ["a","b"]  |  ranked_ids=["a","b"]  |  "a","b"  |  a, b
    """
    # 1) a JSON-style bracket list anywhere in the args
    def _clean(tok: str) -> str:
        # strip whitespace, quotes, and the [id] display brackets the model copies
        return tok.strip().strip('"\'').strip("[]").strip()

    m = _BRACKET_RE.search(args_str)
    if m:
        try:
            val = json.loads(m.group(0).replace("'", '"'))
            if isinstance(val, list):
                return [c for x in val if (c := _clean(str(x)))]
        except json.JSONDecodeError:
            # bracket present but not valid JSON — fall through to token split
            args_str = m.group(0).strip("[]")
    # 2) quoted tokens
    quoted = _QUOTED_RE.findall(args_str)
    if quoted:
        return [c for q in quoted if (c := _clean(q))]
    # 3) bare comma-separated tokens (strip key= prefix if present)
    if "=" in args_str:
        args_str = args_str.split("=", 1)[1]
    return [c for tok in args_str.split(",") if (c := _clean(tok))]


def _parse_tool_call(text: str) -> tuple[str, dict] | None:
    """Return (tool, normalized_args) for the LAST tool call in the text.

    Normalized args:
      search -> {"query": str, "k": int}
      read   -> {"doc_id": str}
      report -> {"ranked_ids": list[str]}
    """
    matches = list(TOOL_CALL_RE.finditer(text)) or list(TOOL_CALL_RE_ANY.finditer(text))
    if not matches:
        # fallback: model emitted a bare {"ranked_ids": [...]} without report(...)
        if '"ranked_ids"' in text or "'ranked_ids'" in text:
            ids = _extract_id_list(text)
            if ids:
                return "report", {"ranked_ids": ids}
        return None
    m = matches[-1]  # the actual call is the last one (after any reasoning)
    tool = m.group("tool").lower()
    args_str = m.group("args").strip()

    if tool == "report":
        return tool, {"ranked_ids": _extract_id_list(args_str)}

    if tool == "search":
        quoted = _QUOTED_RE.findall(args_str)
        query = quoted[0] if quoted else args_str.split(",")[0].strip().strip('"\'')
        km = _K_RE.search(args_str)
        k = int(km.group(1)) if km else 10
        return tool, {"query": query, "k": k}

    if tool == "read":
        quoted = _QUOTED_RE.findall(args_str)
        doc_id = quoted[0] if quoted else args_str.split(",")[0].strip().strip('"\'')
        if "=" in doc_id:
            doc_id = doc_id.split("=", 1)[1].strip().strip('"\'')
        return tool, {"doc_id": doc_id}

    return None


def run_rollout(
    question: str,
    qid: str,
    target_docs_real: set[str],
    registry: ToolRegistry,
    model_fn: Callable[[list[dict]], str],   # messages → model text output
    rollout_idx: int = 0,
    max_turns: int = 10,
    reward_weights: RewardWeights | None = None,
    tokenize_fn: Callable[[str], list[int]] | None = None,
    harness=None,
    objective: str = "ndcg",
    effort: str | None = None,
    latency_max: float | None = None,
) -> RolloutResult:
    """harness=None runs the v1 tools; an agent.harness.Harness runs v2.
    objective (v2 only): ndcg | f1 | recall@k, named in the prompt and scored.
    effort (v2 only): low | medium | high, named in the prompt; latency_max, if set,
    discounts the score by the episode's modelled latency (reward/latency.py)."""
    if harness is not None:
        return _run_rollout_v2(question, qid, target_docs_real, harness, model_fn,
                               rollout_idx, max_turns, reward_weights, tokenize_fn,
                               objective, effort, latency_max)

    messages: list[dict] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Question: {question}"},
    ]
    turns: list[Turn] = []
    tool_calls: list[dict] = []
    all_tokens: list[int] = []

    reported_ids_fake: list[str] = []

    for _ in range(max_turns):
        assistant_text = model_fn(messages)

        if tokenize_fn is not None:
            all_tokens.extend(tokenize_fn(assistant_text))

        turns.append(Turn(role="assistant", content=assistant_text))
        messages.append({"role": "assistant", "content": assistant_text})

        parsed = _parse_tool_call(assistant_text)
        if parsed is None:
            # model didn't emit a valid tool call; treat as report with empty list
            break

        tool, args = parsed

        if tool == "report":
            reported_ids_fake = [str(x) for x in args.get("ranked_ids", [])]
            tool_calls.append({"tool": "report", "args": args, "result_ids": reported_ids_fake})
            break

        elif tool == "search":
            query = args.get("query", args.get("q", ""))
            k = int(args.get("k", 10))
            results = registry.search(query, k=k)
            result_text = registry.format_search_results(results)
            tool_calls.append({"tool": "search", "args": args, "result_ids": [r.doc_id for r in results]})

        elif tool == "read":
            doc_id = args.get("doc_id", args.get("id", ""))
            result_text = registry.read(doc_id)
            tool_calls.append({"tool": "read", "args": args, "result_ids": [doc_id]})

        else:
            result_text = "[unknown tool]"

        if tokenize_fn is not None:
            all_tokens.extend(tokenize_fn(result_text))

        turns.append(Turn(role="tool", content=result_text, tool_name=tool, tool_args=args))
        # Send tool output as a "user" message, not role "tool": we use TEXT tool
        # calls (not native function-calling), and the OpenAI/Azure API rejects a
        # "tool" message that doesn't follow a native tool_calls. "user" works for
        # every backend (vLLM/HF/GPT).
        messages.append({"role": "user", "content": result_text})

    # deobfuscate reported IDs for scoring (targets are REAL ids, so score REAL ids)
    reported_ids_real = registry.obfuscator.deobfuscate(reported_ids_fake)

    raw_output = json.dumps({"ranked_ids": reported_ids_real})
    reward = compute_reward(raw_output, target_docs_real, weights=reward_weights)

    return RolloutResult(
        qid=qid,
        rollout_idx=rollout_idx,
        turns=turns,
        tool_calls=tool_calls,
        reported_ids_fake=reported_ids_fake,
        reported_ids_real=reported_ids_real,
        reward=reward,
        n_turns=len([t for t in turns if t.role == "assistant"]),
        n_tool_calls=len(tool_calls),
        token_ids=all_tokens,
    )


def _run_rollout_v2(
    question: str,
    qid: str,
    target_docs_real: set[str],
    harness,
    model_fn: Callable[[list[dict]], str],
    rollout_idx: int,
    max_turns: int,
    reward_weights: RewardWeights | None,
    tokenize_fn: Callable[[str], list[int]] | None,
    objective: str = "ndcg",
    effort: str | None = None,
    latency_max: float | None = None,
) -> RolloutResult:
    """Same loop as v1, but every tool call goes through an agent.harness.Episode.
    Token counts for the latency model are estimated from characters here (the
    text backends return no usage)."""
    from reward.objectives import user_message
    from reward.latency import LatencyModel, TurnRecorder

    ep = harness.new_episode(max_turns=max_turns)
    messages: list[dict] = [
        {"role": "system", "content": ep.system_prompt},
        {"role": "user", "content": user_message(question, objective, effort, latency_max)},
    ]
    turns: list[Turn] = []
    all_tokens: list[int] = []
    recorder = TurnRecorder()
    new_input = messages[0]["content"] + messages[1]["content"]

    # +1: the report_only_last_turn retry does not count as a turn; otherwise the
    # episode ends (turns_left reaches 0) before the extra iteration is reached
    for _ in range(max_turns + 1):
        assistant_text = model_fn(messages)
        recorder.add_text(new_input, assistant_text)
        if tokenize_fn is not None:
            all_tokens.extend(tokenize_fn(assistant_text))
        turns.append(Turn(role="assistant", content=assistant_text))
        messages.append({"role": "assistant", "content": assistant_text})

        result_text = ep.step(assistant_text, truncated=getattr(assistant_text, "truncated", False))
        if result_text is None:
            break
        if tokenize_fn is not None:
            all_tokens.extend(tokenize_fn(result_text))
        turns.append(Turn(role="tool", content=result_text, tool_name="tools"))
        messages.append({"role": "user", "content": result_text})
        new_input = result_text

    recorder.mark_retrieval(ep.turn_retrieval)
    latency_s = (getattr(harness, "latency_model", None) or LatencyModel()).episode(recorder.turns)
    reported_ids_real = ep.to_real(ep.reported_ids_fake)
    reward = compute_reward(json.dumps({"ranked_ids": reported_ids_real}),
                            target_docs_real, weights=reward_weights, objective=objective,
                            latency_s=latency_s, latency_max=latency_max)
    return RolloutResult(
        qid=qid,
        rollout_idx=rollout_idx,
        turns=turns,
        tool_calls=ep.tool_log,
        reported_ids_fake=ep.reported_ids_fake,
        reported_ids_real=reported_ids_real,
        reward=reward,
        n_turns=len([t for t in turns if t.role == "assistant"]),
        n_tool_calls=ep.n_tool_calls,
        token_ids=all_tokens,
        harness_stats={**ep.stats(), **ep.target_stats(target_docs_real),
                       "latency_s": latency_s, "latency_factor": reward.latency_factor},
    )
