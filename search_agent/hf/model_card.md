---
license: apache-2.0
base_model: Qwen/Qwen3-4B-Instruct-2507
library_name: transformers
pipeline_tag: text-generation
tags:
- halo
- white-circle-halo-competition
- retrieval
- agentic-search
- grpo
datasets:
- PSanni/halo-search-agent-musique
---

# Qwen3-4B-Instruct-2507 search agent (Halo)

Made for the **White Circle Halo Competition** (track `ft-hf`, partner track Modal).

A retrieval agent: given a multi-hop question, it searches a document collection over up to 10 turns
(`search`, `read`, then `report`) and reports a ranked list of the documents that answer the question.
It was trained from [Qwen/Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507)
with reinforcement learning only (Halo async GRPO, CISPO loss, full fine-tuning), 50 steps of
32 questions x 8 rollouts, on 2x H100 on Modal. The reward scores the reported ranking against the gold
supporting paragraphs (NDCG, F2 or recall@k, drawn per question) plus small format and length terms.

## Result

769 held-out MuSiQue validation questions (2 to 4 hops), NDCG of the reported ranking, mean of 3 eval seeds:

| Model | NDCG |
|---|---|
| Qwen3-4B-Instruct-2507 | 0.4032 |
| this model | 0.6004 |

Temperature 0.7, top_p 1.0, max_tokens 2048 per reply, 10 turns. Training and eval share no question.

## Use

Serve it with vLLM (`--enable-auto-tool-choice --tool-call-parser hermes --max-model-len 16384`) and drive it
with the `search_agent` environment and eval command in the code repository (`search_agent/eval_search.py`),
which uses the corpus and index in
[PSanni/halo-search-agent-musique](https://huggingface.co/datasets/PSanni/halo-search-agent-musique).
The agent expects that harness's tools and prompts; as a plain chat model it behaves like the base model.

## Limits

Trained and measured on one corpus (MuSiQue paragraphs) with one retriever (Qwen3-Embedding-0.6B).
It reports documents, not answers. One training seed.
