"""Parse the training config exactly as the trainer will (Halo's own argument parsing and config validation,
including CLI overrides) and print the settings that matter, without loading a model or touching a GPU.

    python search_agent/check_config.py search_agent/grpo_search_qwen3_4b_full.yaml [--key=value ...]
"""

from __future__ import annotations

import sys

import transformers.training_args as _ta

# The check runs on a CPU container; only the bf16 hardware probe needs a GPU, everything else is the real check.
_ta.is_torch_bf16_gpu_available = lambda: True

import search_agent.env  # noqa: E402,F401  registers environment_type "search_agent"
from halo.configs.grpo_environmental import AsyncRolloutConfig, EnvironmentalGRPOScriptArguments, EnvironmentConfig
from halo.configs.parallelism_arguments import ParallelismArguments
from halo.configs.script_arguments import ModelArguments
from halo.entrypoints.script import parse_script_args
from trl import GRPOConfig


def main() -> None:
    args, env, rollout, grpo, model, _ = parse_script_args(
        EnvironmentalGRPOScriptArguments, EnvironmentConfig, AsyncRolloutConfig, GRPOConfig, ModelArguments,
        ParallelismArguments)
    a, r, g = args, rollout, grpo

    class _Safe:  # print "n/a" for a field this Halo/TRL version does not have
        def __init__(self, o):
            self.o = o

        def __getattr__(self, k):
            return getattr(self.o, k, "n/a")

    a, r, g, env, model = (_Safe(x) for x in (a, r, g, env, model))
    rollouts = g.per_device_train_batch_size * g.steps_per_generation
    rows = [
        ("model", model.model_name_or_path), ("use_peft", model.use_peft),
        ("dataset", a.dataset), ("context_fields", a.context_fields),
        ("environment", env.environment_type), ("environment_kwargs", env.environment_kwargs),
        ("max_turns (env guard)", env.max_turns),
        ("rollouts per step", f"{rollouts} = {rollouts // g.num_generations} questions x {g.num_generations}"),
        ("updates per step", g.steps_per_generation * g.num_iterations // g.gradient_accumulation_steps),
        ("learning_rate", g.learning_rate), ("lr_scheduler_type", g.lr_scheduler_type),
        ("warmup_steps", g.warmup_steps),
        ("adam betas", (g.adam_beta1, g.adam_beta2)), ("weight_decay", g.weight_decay), ("optim", g.optim),
        ("max_grad_norm", g.max_grad_norm), ("loss_type", g.loss_type), ("beta (KL)", g.beta),
        ("epsilon / epsilon_high", (g.epsilon, g.epsilon_high)), ("scale_rewards", g.scale_rewards),
        ("max_steps", g.max_steps), ("save_steps", g.save_steps), ("save_total_limit", g.save_total_limit),
        ("save_only_model", g.save_only_model), ("output_dir", g.output_dir), ("run_name", g.run_name),
        ("report_to", g.report_to), ("bf16", g.bf16),
        ("temperature / top_p", (r.rollout_temperature, r.rollout_top_p)),
        ("rollout_max_tokens", r.rollout_max_tokens), ("max_train_row_tokens", r.max_train_row_tokens),
        ("max_concurrent_rollouts", r.max_concurrent_rollouts), ("enable_prefetch", r.enable_prefetch),
        ("episode_timeout", r.episode_timeout),
    ]
    for k, v in rows:
        print(f"{k:28s} {v}")
    print("CONFIG OK")


if __name__ == "__main__":
    main()
