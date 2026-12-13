---
title: Teaching a 4B model to search with Halo
emoji: 🔎
colorFrom: blue
colorTo: gray
sdk: static
pinned: false
license: apache-2.0
---

# Teaching a 4B model to search with Halo

Team lead: @PSanni

Track: `ft-hf` (Qwen/Qwen3-4B-Instruct-2507). Best-use track: Modal.

## What and why

Retrieval for multi-hop questions fails when one search is not enough: the second paragraph you need is only
findable once you have read the first. We trained Qwen3-4B-Instruct-2507 to work as a search agent: it searches
a corpus over several turns, reads documents, and reports a ranked list of the paragraphs that answer the question.
The model is scored on that ranking, not on an answer, so it is useful as the retrieval step in front of any reader.

## Method

- **Environment.** A new Halo environment, `search_agent` (`search_agent/env.py`), talks to a local search service
  (`search_agent/service.py`). The agent has `search`, `read` and `report` tools and at most 10 turns. Search is
  dense retrieval over about 100k MuSiQue paragraphs, embedded with Qwen3-Embedding-0.6B in a FAISS index.
- **Reward.** The reported ranking is scored against the gold supporting paragraphs. Each training question draws
  one objective (NDCG, F2 or recall@k) and one of several system-prompt variants, plus small format and length terms.
- **Training.** Halo async GRPO with the CISPO loss, full fine-tuning, no SFT. Each step is 32 questions x 8
  rollouts, rollout temperature 1.0, 2048 tokens per reply. Three stages, 50 steps in all:
  1. `grpo_search_qwen3_4b_full.yaml`, lr 4e-6, from the base model; checkpoint 10 kept.
  2. The same config from that checkpoint at lr 1e-6 with a fresh optimizer, steps 11 to 40.
  3. A resume of stage 2 at its step 30 on a new mix of unseen training questions (25/45/30 percent 2/3/4-hop,
     `grpo_search_qwen3_4b_hop34.yaml`), steps 41 to 50.
- **Data.** 9,600 training questions from MuSiQue's train split; the eval uses 769 questions from its validation
  split. They share no question and no MuSiQue sub-question.

## Results

769 held-out MuSiQue validation questions, NDCG of the reported ranking, mean of 3 eval seeds, temperature 0.7,
scored with Halo's `eval_env.py` through one command:

| Model | NDCG |
|---|---|
| Qwen3-4B-Instruct-2507 | 0.4033 |
| After 50 RL steps | 0.6003 |

Per seed: 0.4045 / 0.4024 / 0.4030 for the base model, 0.5964 / 0.5988 / 0.6058 for ours. Numbers are rounded
against us. Logs and per-question scores are in `competition/artifacts/`.

How the eval set was used: we scored checkpoints on these 769 questions during training and used the scores to
choose the checkpoint stage 2 started from and when to change the learning rate and the question mix. The model
never trained on them, but the choices were made with them in view. So we also scored both models once on the
1,306 other MuSiQue validation questions, which no training run, eval or decision had touched:

| Model | NDCG, 1,306 untouched questions (seed 0) |
|---|---|
| Qwen3-4B-Instruct-2507 | 0.3746 |
| After 50 RL steps | 0.5737 |

The gain, +0.199 (paired bootstrap 95% CI +0.180 to +0.218), matches the +0.197 on the 769 set. Ours is better on
667 of these questions, equal on 459 and worse on 180.

## How to reproduce

Code: the `work` branch of [PSanni/halo](https://github.com/PSanni/halo). Serve the model on one GPU in the public
`halo:vllm-0.32.0-1.3.1` image:

```bash
vllm serve PSanni/Qwen3-4B-Instruct-2507-search-agent-halo --served-model-name search --max-model-len 16384 \
    --enable-auto-tool-choice --tool-call-parser hermes
```

then, in the public `halo:hopper-1.3.1` image, from the repository root:

```bash
python search_agent/eval_search.py --base_url http://localhost:8000/v1 --model search --seed 0 \
    --data PSanni/halo-search-agent-musique --out /tmp/halo-search-eval
```

It downloads the corpus, index and questions, starts the search service on CPU and writes `summary.json`. Serve
`Qwen/Qwen3-4B-Instruct-2507` under the same name for the baseline. Training: `modal run
search_agent/modal_app.py::train`, then `::train2_remote` and `::train3_remote`.

## Models and data used

| What | Version |
|---|---|
| [Qwen/Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) (base model, Apache-2.0) | `cdbee75f17c01a7cc42f958dc650907174af0554` |
| [Qwen/Qwen3-Embedding-0.6B](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B) (retriever, Apache-2.0) | `97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3` |
| MuSiQue (Trivedi et al., TACL 2022, CC BY 4.0) via [bdsaglam/musique](https://huggingface.co/datasets/bdsaglam/musique) | `22873a405dd809893b22ada0b499299fb612d2df` |
| Halo | 1.3.1, competition branch `f46dfdbb` |

Released: model [PSanni/Qwen3-4B-Instruct-2507-search-agent-halo](https://huggingface.co/PSanni/Qwen3-4B-Instruct-2507-search-agent-halo),
data [PSanni/halo-search-agent-musique](https://huggingface.co/datasets/PSanni/halo-search-agent-musique).
Coding agent: Claude Code (claude-opus-5-5).

## Platforms used

**Modal.** All training and evaluation ran on Modal:

- Training: one container with 2x H100 per stage, the Halo trainer on one GPU and the vLLM rollout server plus the
  search service on the other, with NCCL weight sync between them. About 6 hours of wall time for the three stages
  (about 12 H100-hours).
- Evaluation: one H100 running vLLM for the served model, and a 16-CPU container running the eval command and
  the search service, connected through a Modal tunnel.
- Storage: a Modal volume for the corpus, index, data and checkpoints.
- Total Modal spend: about $210 for the whole project, including runs and experiments beyond the submitted model.

## Limits

One corpus (MuSiQue paragraphs) and one retriever; transfer to other corpora is not measured here. The agent
reports documents, not answers, so answer accuracy is not measured. One training seed; the three repeats are eval
seeds.
