---
license: cc-by-4.0
language:
- en
tags:
- halo
- white-circle-halo-competition
- retrieval
- multi-hop
- agentic-search
size_categories:
- 100K<n<1M
---

# Halo search agent data (MuSiQue)

Made for the **White Circle Halo Competition** (track `ft-hf`). Everything needed to train and evaluate
the [search agent](https://huggingface.co/PSanni/Qwen3-4B-Instruct-2507-search-agent-halo), built from
[MuSiQue](https://aclanthology.org/2022.tacl-1.31/) (Trivedi et al., TACL 2022, CC BY 4.0) through the
Hugging Face mirror [bdsaglam/musique](https://huggingface.co/datasets/bdsaglam/musique).

| Path | What |
|---|---|
| `musique_full/texts.jsonl` | The search corpus: about 100k paragraphs from MuSiQue train and validation |
| `musique_full/embeddings.faiss` | FAISS index of those paragraphs, embedded with [Qwen/Qwen3-Embedding-0.6B](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B) |
| `musique_full/docid_to_row.json`, `musique_full/id_salt.json` | Document ids to index rows, and the salt for the ids the agent sees |
| `eval/musique_769.jsonl` | The eval set: 769 MuSiQue validation questions (417 2-hop, 220 3-hop, 132 4-hop) with their gold paragraphs |
| `train/stage1_2.jsonl` | Training rows of stages 1 and 2: 9,600 MuSiQue train questions |
| `train/stage3_hop34.jsonl` | Training rows of stage 3: 3,000 questions, 25/45/30 percent 2/3/4-hop |

A training row holds `prompt`, `answer`, `qid`, `target_docs` (gold paragraph ids), `n_hops`, the reward
`objective` drawn for it and the system-prompt variant. The training questions come from MuSiQue's train split,
the eval questions from its validation split; they share no question and no single-hop sub-question.

Code that builds it: `search_agent/prepare_data.py`, `search_agent/make_hop_mix.py` and
`search_agent/v2eval/scripts/build_corpus.py` in the code repository. The eval command
(`search_agent/eval_search.py --data PSanni/halo-search-agent-musique`) downloads `musique_full/` and `eval/`.
