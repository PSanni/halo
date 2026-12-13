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

**In one line:** 50 steps of reinforcement learning in Halo, with no supervised data, turn Qwen3-4B-Instruct-2507 into
a search agent that finds the evidence for multi-hop questions: NDCG **0.4033 → 0.6003** on 769 held-out MuSiQue
questions (3 seeds each), and **0.3746 → 0.5737** on 1,306 questions no part of the work had touched.

## 1. The task

Many questions need more than one search. "Who owns the record label of the performer of *Please Remember Me*?" can
only be answered by finding the song, then its performer, then the performer's label, then the label's owner. Each
document says where to look next, and none of them can be found from the question alone.

We train the model to do this retrieval step, not to answer. Over up to 10 turns it calls `semantic_search`,
`lexical_search` and `read` on a corpus of about 100,000 MuSiQue paragraphs, then calls `report` with a ranked list of
the paragraphs that answer the question. It is scored by how well that ranking matches the gold supporting paragraphs
(NDCG). A model that does this well can sit in front of any reader model.

## 2. What we built in Halo

- **A Halo environment, `search_agent`** (`search_agent/env.py`). Each episode opens a session on a local search
  service, sends every model turn to it, and closes with a grade. Halo's own episode loop, rollout parser and
  `eval_env.py` drive it, in training and in evaluation alike.
- **A search service** (`search_agent/service.py`). It holds the corpus, a FAISS index of
  [Qwen3-Embedding-0.6B](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B) vectors and a BM25 index, runs the tool
  calls, hides document ids behind salted short ids (so the model cannot guess them), and computes the reward.
- **The reward**, scored on the reported ranking; section 3 explains it in full.
- **Training.** Halo async GRPO with the CISPO loss and full fine-tuning; no supervised warm-up. Each step is 32
  questions × 8 rollouts, rollout temperature 1.0, 2048 tokens per reply, constant learning rate, Adam betas 0.95/0.95,
  no weight decay.
- **Data.** 9,600 training questions from MuSiQue's train split (2 to 4 hops). The eval questions come from its
  validation split; the two share no question and no MuSiQue sub-question.

## 3. The reward

The model gets one number per episode, computed by the search service when the episode ends
(`search_agent/vendor/reward/composite.py`):

```
reward = score(objective, reported ranking, gold paragraphs)    in [0, 1]
       + 0.1 × format                                           0.1 if the report is a valid, non-empty list
       + length penalty                                         NDCG objective only, ≤ 0
```

**The score.** Each training question draws one objective, and the user message names it in plain words, so the
model is asked for different things on different questions and has to read which one:

| Objective | Share of training questions | What the prompt tells the model |
|---|---|---|
| NDCG | 1/3 | "Rank the relevant documents first; their order matters most, and irrelevant documents above them cost you." |
| F2 | 1/3 | "Report the relevant documents. A missing relevant document costs about four times as much as an extra irrelevant one. Order does not matter." |
| Recall@k, k ∈ {1, 2, 5, 10, 20, 50} | 1/3, split evenly over k | "Get as many relevant documents as you can into the top k of your ranking; irrelevant ones are not penalised." |

NDCG uses binary relevance: a gold paragraph at rank i adds 1/log2(i+1), divided by the best possible value, and a
repeated id takes a slot without adding anything. We train on a mix rather than on NDCG alone because each objective
alone teaches a habit: recall@50 rewards reporting everything, F2 rewards a complete but short list, recall@1 rewards
putting the single best paragraph first, and NDCG rewards order. Mixing them, with the objective named in the prompt,
teaches the model to search thoroughly and then shape the report to what is asked. The eval always asks for NDCG.

**The format term** (0.1) is paid only when the episode ends with a parseable `report` holding at least one id, so
an empty report earns nothing at all. Ids the model never saw cannot score, because the service hides real document ids
behind salted short ids that exist only in this episode's search results.

**The length penalty** applies only under NDCG, which by itself does not punish padding the list with extra
documents after the gold ones. Past 1.5 times the number of gold paragraphs, each extra document costs
0.3 / (number of gold paragraphs). F2 already punishes extra documents, and recall@k ignores everything after the top k.

**Worked example.** A 3-hop question with gold paragraphs A, B and C; X, Y, Z and W are wrong:

| Report | NDCG | F2 | Recall@1 | Recall@5 |
|---|---|---|---|---|
| `[A, B, C]` | 1.10 | 1.10 | 0.43 | 1.10 |
| `[X, A, B, C]` | 0.83 | 1.04 | 0.10 | 1.10 |
| `[A, X, B]` | 0.80 | 0.77 | 0.43 | 0.77 |
| `[A, B, C, X, Y, Z, W]` | 0.80 | 0.89 | 0.43 | 1.10 |
| `[A]` | 0.57 | 0.48 | 0.43 | 0.43 |
| nothing | 0.00 | 0.00 | 0.00 | 0.00 |

(Each value is the full reward, format term included, computed with the training code.)

**From reward to update.** All 8 attempts at a question share the same objective and the same system-prompt variant
(one of 36 wordings of the instructions, drawn per question, so the model does not overfit to one phrasing). Halo's
GRPO turns the 8 rewards into advantages by subtracting the group's mean and dividing by its standard deviation, and
groups where all 8 attempts scored the same are dropped, since they carry no signal. The policy update is CISPO
(Halo's `loss_type: cispo`), with no KL penalty.

## 4. What went wrong, and what we did about it

Ranked by how much each one mattered to the result.

### Problem 1 (the main one): the base model barely searches, and guesses the chain from memory

Before training, Qwen3-4B-Instruct-2507 makes 2.2 searches per question on average, and **13% of its reports come
without a single search**. On multi-hop questions it fills the missing links from its own memory instead of looking
them up, so it reports documents about the wrong entities.

![Searches per episode](fig/searches.png)

A real example from the eval (a 3-hop question, seed 0 of both runs):

> **Who is the owner of the record label of the Please Remember Me performer?** (gold answer: Warner Music Group)

| Turn | Base model (NDCG 0.00) | After training (NDCG 1.00) |
|---|---|---|
| 1 | `lexical_search("Please Remember Me performer")`: finds the song's page, which names Rodney Crowell | `semantic_search("Please Remember Me performer")`: finds the same page |
| 2 | Ignores it and assumes from memory a Beatles song on Capitol Records: `lexical_search("Capitol Records owner")` | Notes that the song is Rodney Crowell's and searches once more to be sure |
| 3 | `semantic_search("who owns Capitol Records")`: pages about Sony Music | `semantic_search("Rodney Crowell record label")`: finds his album *Ain't Living Long Like This*, released by Warner Bros. Records |
| 4 | Reports a Beatles page and a Sony page. Neither is gold, and the song's page it had found is left out | `semantic_search("Warner Bros. Records owner")`: finds the Warner Records page |
| 5 | | Checks the label once more |
| 6-8 | | `read`s the three candidate documents |
| 9 | | Reports the song, the album and Warner Records: all three gold paragraphs |

Reinforcement learning fixed this without any example traces. After training the model searches 5.8 times per
question, reads documents (1.1 reads per question, against 0.08), and almost never reports without searching (1 of
2,307 episodes). It now sees 70% of the gold paragraphs (base 47%) and reports 58% (base 36%). The gain is largest
where following the chain matters most: the 3-hop score nearly doubles.

![NDCG by question depth](fig/by_hop.png)

### Problem 2: a learning rate that looked fine for 10 steps grew a runaway habit

Our first run used a learning rate of 4e-6. (A trial at 6e-6 had been worse still: within 8 steps the tool calls per
episode went from 3.5 to 16.5 and entropy fell from 0.42 to 0.25.) At 4e-6 the first 10 steps looked good: the
training score rose from 0.35 to about 0.55 and the model began to search more. Then it kept going. Between steps 10
and 20 searches per episode climbed from 4.6 to 12, entropy from 0.52 to 0.62, and up to 8.6% of episodes ran out of
turns without reporting. On our development eval, checkpoint 20 scored below checkpoint 10 (0.458 against 0.466),
with 23% of episodes out of turns and 28% reporting nothing.

**What we did:** we went back to checkpoint 10, before the habit, and continued at 1e-6 with a fresh optimizer, with
an automatic brake that stops the run if the 5-step mean of out-of-turns episodes passes 3%. The habit never came back
(out of turns stayed at 0-3%, searches steady at 5-7), and ten steps later the development eval was at **0.579, +0.113
over checkpoint 10**. This restart was the biggest single improvement of the project.

![Training dynamics](fig/training.png)

### Problem 3: a plateau at about 0.59 from step 30

From step 30 the development eval stopped moving (0.596, 0.591, 0.595 at steps 30, 40, 50). We went through 9,728
saved training rollouts and the eval traces to find out why:

- **The reward points the right way.** Within a group of 8 attempts, the score correlates +0.59 with the share of gold
  paragraphs the attempt saw, and extra searches at equal success cost nothing. So the reward was not telling the
  model to stop searching early.
- **The misses are concentrated.** 57% of eval questions miss at least one gold paragraph during search, and they hold
  83% of the lost NDCG. In half of the misses the paragraph of the previous hop had already been seen, so the model had
  the clue and did not follow it; 60% of these questions ended with two or more turns unused.
- **Some paragraphs are never found.** Across 8 attempts at a question, 45% of gold paragraphs are found by all
  attempts, 36% by some and 19% by none. That last group is 53% of all misses, and with no successful attempt there is
  nothing for GRPO to reinforce.
- **Credit is blunt.** GRPO gives one advantage to the whole episode. Turns that found a gold paragraph were pushed
  down in 38% of cases (their episode did worse than its group), and turns that found nothing were pushed up in 48%.
- **Later searches pay less.** The chance that the next search finds a new gold paragraph falls from 48% for the first
  search to 32%, 20%, 15%, 12% and 10%, while near-repeat queries rise from 18% to 55%.

**What we did:** most of the remaining loss was on 3- and 4-hop questions, so stage 3 continued from step 40 on a new
mix of 3,000 unseen questions: 25% 2-hop, 45% 3-hop, 30% 4-hop. At step 50, 3-hop questions saw more of their gold
paragraphs (+0.032, interval +0.003 to +0.061) and 2-hop questions did not get worse, but the overall development
score stayed at 0.595. The plateau is not solved; the diagnosis says why, and section 7 says what we would try next.

![Development checkpoints](fig/checkpoints.png)

*Development eval: our own scoring script on the same 769 questions, one seed, used during training to compare
checkpoints. Its base-model score (0.397) differs slightly from the submission eval (0.4033) because the scripts
differ; every submission number on this page comes from Halo's `eval_env.py`.*

### Problem 4: running Halo's online RL with a custom environment on Modal

Halo's environment GRPO needs a vLLM rollout server next to the trainer, with NCCL weight sync between them, and the
trainer and the server come from two different images. We put a vLLM venv inside the Halo training image, with the
same Halo vLLM patches and the same NCCL pin that Halo's vLLM image uses, so the trainer (GPU 0) and the rollout server
plus the search service (GPU 1) run in one Modal container with 2× H100. The search service was the next bottleneck:
at Modal's default CPU reservation it handled about 35 searches a second, too slow for 256 rollouts searching at once;
with 16 CPUs it handled 130-180, so the training container gets 32. A training step took 6 to 10 minutes.

## 5. Results

All numbers come from one command (`search_agent/eval_search.py`, which runs Halo's `eval_env.py` under the training
config), with each model served on one H100 in the public `halo:vllm-0.32.0-1.3.1` image; temperature 0.7, top_p 1.0,
2048 tokens per reply, 10 turns. Numbers are rounded against us.

| 769 held-out questions | seed 0 | seed 1 | seed 2 | mean |
|---|---|---|---|---|
| Qwen3-4B-Instruct-2507 | 0.4045 | 0.4024 | 0.4030 | **0.4033** |
| After 50 RL steps | 0.5964 | 0.5988 | 0.6058 | **0.6003** |

**How the eval set was used.** We scored checkpoints on these 769 questions during training and used the scores to
choose the checkpoint stage 2 started from, and when to change the learning rate and the question mix. The model never
trained on them, but the choices were made with them in view. So we also scored both models once on the 1,306 other
MuSiQue validation questions, which no training run, eval or decision had touched:

| 1,306 untouched questions (seed 0) | NDCG |
|---|---|
| Qwen3-4B-Instruct-2507 | 0.3746 |
| After 50 RL steps | 0.5737 |

The gain, +0.199 (paired bootstrap 95% interval +0.180 to +0.218), matches the +0.197 on the 769 set. The trained model
is better on 667 of these questions, equal on 459 and worse on 180.

## 6. What we learned along the way

- **The retriever caps the agent.** The search service never sends Qwen3-Embedding's query instruction. With the
  instruction and the larger [Qwen3-Embedding-4B](https://huggingface.co/Qwen/Qwen3-Embedding-4B), the same trained
  model scores 0.639 on the development eval (+0.044) and the base model 0.405: the trained agent gains more from a
  better retriever than the base model does, because the base model stops after two searches. All other numbers on
  this page use the retriever the model was trained with.
- **Seen is not reported.** The trained model sees 70% of the gold paragraphs but reports 58%: about 12 points are lost
  at the reporting step, not in search.
- **Watch behaviour, not only the score.** The learning-rate problem showed first in searches per episode, entropy and
  out-of-turns episodes, while the training score still looked fine.

## 7. Limits and next steps

- One corpus (MuSiQue paragraphs) and one retriever. We did not measure other corpora here.
- The agent reports documents, not answers, so answer accuracy is not measured.
- One training seed; the three repeats are eval seeds. Training rollouts used temperature 1.0, the eval 0.7.
- Next, from the diagnosis in problem 3 (section 4): credit per turn instead of per episode, more attempts per question for the
  hard ones (19% of gold paragraphs were found by no attempt), and training with the better retriever and its query
  instruction.

## 8. How to reproduce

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
`Qwen/Qwen3-4B-Instruct-2507` under the same name for the baseline. Add
`--questions $PWD/competition/artifacts/eval/fresh1306_questions.jsonl` for the untouched set. Training:
`modal run search_agent/modal_app.py::train`, then `::train2_remote` and `::train3_remote`. Logs and per-question
scores are under `competition/artifacts/`.

## 9. Models and data used

| What | Version |
|---|---|
| [Qwen/Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) (base model, Apache-2.0) | `cdbee75f17c01a7cc42f958dc650907174af0554` |
| [Qwen/Qwen3-Embedding-0.6B](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B) (retriever, Apache-2.0) | `97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3` |
| MuSiQue (Trivedi et al., TACL 2022, CC BY 4.0) via [bdsaglam/musique](https://huggingface.co/datasets/bdsaglam/musique) | `22873a405dd809893b22ada0b499299fb612d2df` |
| Halo | 1.3.1, competition branch `f46dfdbb` |

Released: model [PSanni/Qwen3-4B-Instruct-2507-search-agent-halo](https://huggingface.co/PSanni/Qwen3-4B-Instruct-2507-search-agent-halo),
data [PSanni/halo-search-agent-musique](https://huggingface.co/datasets/PSanni/halo-search-agent-musique).
Coding agent: Claude Code (claude-opus-5-5).

## 10. Platforms used

**Modal.** All training and evaluation ran on Modal:

- Training: one container with 2× H100 per stage, the Halo trainer on one GPU and the vLLM rollout server plus the
  search service on the other, with NCCL weight sync between them. About 6 hours of wall time for the three stages
  (about 12 H100-hours); a step cost about $2.
- Evaluation: one H100 running vLLM for the served model, and a 16-CPU container running the eval command and the
  search service, connected through a Modal tunnel.
- Storage: a Modal volume for the corpus, index, data and checkpoints.
- Total Modal spend: about $210 for the whole project, including runs and experiments beyond the submitted model.
