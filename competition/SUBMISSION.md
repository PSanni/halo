# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-hf <!-- for example opt-gemma or ft-gpt-oss -->
- Model: Qwen/Qwen3-4B-Instruct-2507 <!-- its Hub ID, for example openai/gpt-oss-20b: the same value as extra.model in submission.yaml -->
- Category (optimization tracks): <!-- data-processing | tokenization | sft-step-time | async-rl | weight-sync | other -->
- Reference row (optimization tracks): <!-- the row ID, the same value as extra.reference_row in submission.yaml -->
- Best-use tracks: modal <!-- modal, baseten, nebius, openrouter, firecrawl, lovable, white-circle, or none -->
- Team lead: @PSanni <!-- @github-handle -->
- Branch of the public fork that holds the final code: work <!-- for example work -->

## What changed and why

<!-- Three to six sentences: what you changed, where in Halo, and why it is better. -->

A new Halo environment, `search_agent` (`search_agent/env.py`), trains Qwen3-4B-Instruct-2507 as a retrieval agent. Over up to 10 turns it searches a 100k-paragraph MuSiQue corpus (dense retrieval with Qwen3-Embedding-0.6B, served by `search_agent/service.py`), reads documents, and reports a ranked list of the paragraphs that answer a multi-hop question. The reward scores that ranking against the gold supporting paragraphs (NDCG, F2 or recall@k, drawn per question), plus small format and length terms. Training is Halo async GRPO (CISPO loss, full fine-tuning, 32 questions x 8 rollouts per step) on Modal, in three stages totalling 50 steps (see `notes` in the manifest). The trained agent finds far more of the evidence a multi-hop question needs than the base model does.

## Result

<!-- The headline number without and with your change, the unit, and the conditions that fix it: GPU type and
count, model, sequence length, batch size, seed, repeats. Then one line per measured point, slowdowns included. -->

NDCG of the reported ranking against the gold paragraphs, on 769 held-out MuSiQue validation questions (2 to 4 hops): **0.4033 for the base model, 0.6003 for ours**, mean of 3 eval seeds each. Each model was served on one H100 with vLLM 0.32.0. The eval used temperature 0.7, top_p 1.0, max_tokens 2048 and 10 turns. Training seed 42. Rounded to 4 decimals against us; per-episode scores and logs are under `competition/artifacts/`.

- eval seed 0: 0.4045 → 0.5964
- eval seed 1: 0.4024 → 0.5988
- eval seed 2: 0.4030 → 0.6058

## How to reproduce

```bash
python search_agent/eval_search.py --base_url http://localhost:8000/v1 --model search --seed 0 --data PSanni/halo-search-agent-musique --out /tmp/halo-search-eval
```

<!-- GPUs it needs, the GPU type you measured on, and how many minutes it takes. -->

Serve the model to score on port 8000 first, in the public `halo:vllm-0.32.0-1.3.1` image, with `--served-model-name search --max-model-len 16384 --enable-auto-tool-choice --tool-call-parser hermes`. One H100, about 14 minutes per seed including the server start. Run the command in the public `halo:hopper-1.3.1` image; the search service runs on CPU. Training: `modal run search_agent/modal_app.py::train`, then `::train2_remote` and `::train3_remote` (2x H100).

## What it builds on

<!-- Anyone else's published work you reused, with links, or "nothing". The same entries as builds_on. -->

- MuSiQue (Trivedi et al., TACL 2022), questions and paragraphs, via the Hugging Face mirror [bdsaglam/musique](https://huggingface.co/datasets/bdsaglam/musique)
- [Qwen/Qwen3-Embedding-0.6B](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B), the dense retriever's embedding model
- [Qwen/Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507), the base model

## Limits

<!-- Where it does not help, what it costs, what you did not test. -->

Measured on one corpus (MuSiQue paragraphs) with one retriever; transfer to other corpora was not measured here. The agent reports documents, not answers, so answer accuracy is not measured. One training seed; the three repeats are eval seeds. Training rollouts used temperature 1.0, the eval 0.7. The 769 eval questions were scored during training and guided the choice of checkpoint, learning rate and question mix; the model never trained on them. On 1,306 validation questions nothing had touched (one seed), the gain holds: 0.3746 → 0.5737.

Trajectories are not attached: the only Claude Code session used for this work also holds private material from unrelated work on the same machine, which cannot be safely redacted.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @PSanni, 2026-12-12 (solo)
