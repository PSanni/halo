"""
Analytic latency model for one episode (SID-2 §3.3).

SID-2 does not use wall-clock time for the reward: it depends on how episodes are
batched on the training cluster. Instead each episode is replayed as the forward
passes a production server would run:

    L = sum over passes p of max(t_mem(p), t_comp(p))  +  tau_backend * N_backend

  t_mem(p)  = (W + c * K(p)) / BW      read the weights once per batch pass, plus
                                       the KV cache of the c requests in the batch
  t_comp(p) = 2 * A * n(p) * c / FLOPS n(p) tokens processed per request in the pass
  N_backend = turns with at least one search call (several in one turn count once;
              reads are served from the episode cache and cost no round trip)

Each turn is one prefill pass over the new input tokens, then one decode pass per
generated token (or per `accepted` tokens with speculative decoding). A request is
assumed to share its batch with c-1 statistically identical requests.

Token counts come from the server's usage (prompt/completion tokens) when available,
or from character counts (/4) otherwise.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field


@dataclass(frozen=True)
class ModelProfile:
    n_total: float              # parameters
    n_active: float             # active parameters (FLOPs per token / 2)
    kv_elems_per_token: int     # layers x kv_heads x head_dim x 2 (K and V)
    weight_bytes: float = 2.0   # bf16
    kv_bytes: float = 2.0


@dataclass(frozen=True)
class GPUProfile:
    bandwidth: float            # bytes/s
    flops: float                # dense bf16 FLOP/s


# Qwen3-4B: 36 layers, 8 KV heads, head_dim 128
QWEN3_4B = ModelProfile(n_total=4.02e9, n_active=4.02e9, kv_elems_per_token=36 * 8 * 128 * 2)

GPUS = {
    "h100_nvl": GPUProfile(bandwidth=3.9e12, flops=835e12),
    "h100_sxm": GPUProfile(bandwidth=3.35e12, flops=989e12),
    "a100": GPUProfile(bandwidth=2.0e12, flops=312e12),
    "b200": GPUProfile(bandwidth=8.0e12, flops=2.25e15),   # SID-2's serving GPU
}


@dataclass
class TurnCost:
    new_input_tokens: int       # tokens prefilled this turn (not in the prefix cache)
    output_tokens: int
    context_tokens: int         # tokens already in context before this turn's prefill
    retrieval: bool             # the tool calls that followed included a search


def approx_tokens(text: str) -> int:
    return max(1, math.ceil(len(text) / 4)) if text else 0


@dataclass
class LatencyModel:
    model: ModelProfile = QWEN3_4B
    gpu: GPUProfile = field(default_factory=lambda: GPUS["h100_nvl"])
    concurrency: int = 8        # SID-2: one B200 at 8 concurrent queries
    backend_s: float = 0.1      # tau_backend per retrieval turn
    accepted: float = 1.0       # tokens accepted per decode pass (speculative decoding)

    @classmethod
    def for_gpu(cls, name: str, **kw) -> "LatencyModel":
        if name not in GPUS:
            raise ValueError(f"unknown GPU profile {name!r}; expected one of {sorted(GPUS)}")
        return cls(gpu=GPUS[name], **kw)

    def pass_time(self, tokens: float, context: float) -> float:
        m, c = self.model, self.concurrency
        t_mem = (m.n_total * m.weight_bytes + c * context * m.kv_elems_per_token * m.kv_bytes) \
            / self.gpu.bandwidth
        t_comp = 2 * m.n_active * tokens * c / self.gpu.flops
        return max(t_mem, t_comp)

    def turn_time(self, t: TurnCost) -> float:
        prefill = self.pass_time(t.new_input_tokens, t.context_tokens) if t.new_input_tokens else 0.0
        passes = math.ceil(t.output_tokens / self.accepted) if t.output_tokens else 0
        # the KV cache grows during decoding; price every pass at the mid-point context
        mid = t.context_tokens + t.new_input_tokens + t.output_tokens / 2
        decode = passes * self.pass_time(self.accepted, mid)
        return prefill + decode + (self.backend_s if t.retrieval else 0.0)

    def episode(self, turns: list[TurnCost]) -> float:
        return sum(self.turn_time(t) for t in turns)


def latency_factor(latency_s: float, latency_max: float | None) -> float:
    """SID-2's multiplicative discount max(0, 1 - L / L_max) (1 when L_max is None)."""
    if latency_max is None:
        return 1.0
    if latency_max <= 0:
        raise ValueError("latency_max must be positive")
    return max(0.0, 1.0 - latency_s / latency_max)


class TurnRecorder:
    """Builds TurnCosts from a chat loop, one call per assistant turn.

    With server usage, pass prompt_tokens / completion_tokens; prompt_tokens
    covers the whole context, so the new input is what grew since the last call.
    Without usage, pass the new input text and output text and tokens are
    approximated from characters.
    """

    def __init__(self) -> None:
        self.turns: list[TurnCost] = []
        self._ctx = 0

    def add_usage(self, prompt_tokens: int, completion_tokens: int) -> None:
        new = max(prompt_tokens - self._ctx, 0)
        self.turns.append(TurnCost(new, completion_tokens, prompt_tokens - new, False))
        self._ctx = prompt_tokens + completion_tokens

    def add_text(self, new_input_text: str, output_text: str) -> None:
        new, out = approx_tokens(new_input_text), approx_tokens(output_text)
        self.turns.append(TurnCost(new, out, self._ctx, False))
        self._ctx += new + out

    def mark_retrieval(self, flags: list[bool]) -> None:
        """flags[i]: the tool calls after assistant turn i included a search."""
        for t, f in zip(self.turns, flags):
            t.retrieval = bool(f)
