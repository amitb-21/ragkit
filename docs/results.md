# Results

Every number comes from a row in `eval/results/runs.jsonl`, which records the config hash, git
commit, split, model IDs and 95% bootstrap intervals over questions. Metrics are on documents (the
best chunk of each); nDCG uses linear gain. Per-question outputs stay local.

## Step 2.3: first baselines (commit `97224bc`, fixed 400-token chunks)

### BM25 sanity check (split `all`: reproduces a published number, decides nothing)

| Dataset | Questions | nDCG@10 [95% CI] | Recall@100 | Published nDCG@10 |
|---|---|---|---|---|
| SciFact | 300 | 0.662 [0.615, 0.707] | 0.879 | about 0.66 |
| NFCorpus | 323 | 0.304 [0.270, 0.338] | 0.236 | about 0.33 |

Published values are the BEIR paper's BM25 (Table 2), as listed in the implementation plan,
section 17. SciFact matches. NFCorpus is about 2-3 points low, which is within what a different
analyzer explains: this BM25 uses plain words, with no stemming or stop words. BM25 parameters are
k1 = 0.9, b = 0.4; titles are indexed.

### Dense sanity check (split `all`, commit `5f28c1a`)

bge-small-en-v1.5 on all 300 SciFact questions, against the MTEB results on its model card
([BAAI/bge-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5), README `model-index`,
"MTEB SciFact", test split, read at repository commit `5c38ec7`):

| Metric | Here | Published |
|---|---|---|
| nDCG@10 | 0.711 [0.667, 0.753] | 0.713 |
| MRR@10 | 0.681 | 0.682 |
| Recall@10 | 0.833 | 0.836 |
| Recall@100 | 0.942 | 0.942 |

The gap is 0.2 points of nDCG@10, so the query prefix and normalisation are right. Here documents
are cut into 400-token chunks and scored by their best one; the published run embeds each document
once.

### B0 (BM25) and B1 (dense, bge-small-en-v1.5) on `dev`

| Dataset | Questions | Config | nDCG@10 [95% CI] | MRR@10 | Recall@10 | Recall@100 |
|---|---|---|---|---|---|---|
| SciFact | 90 | b0-bm25 | 0.710 [0.626, 0.789] | 0.681 | 0.813 | 0.889 |
| SciFact | 90 | b1-dense | 0.769 [0.693, 0.840] | 0.741 | 0.867 | 0.944 |
| NFCorpus | 97 | b0-bm25 | 0.274 [0.217, 0.331] | 0.470 | 0.095 | 0.195 |
| NFCorpus | 97 | b1-dense | 0.322 [0.257, 0.386] | 0.507 | 0.095 | 0.245 |

Dense is ahead of BM25 on nDCG@10 on both sets. These are separate intervals, and they overlap;
the paired comparison comes with `bench report` (step 2.4). NFCorpus recall is low for every
system because its questions have many relevant documents (38 on average).

## Step 2.3: English analyzer for BM25

`keyword_index.analyzer: english` removes Lucene's English stop words and applies Porter stemming.

### Sanity check (split `all`: decides nothing)

| Dataset | Questions | Analyzer | Commit | nDCG@10 [95% CI] | Recall@100 | Published nDCG@10 |
|---|---|---|---|---|---|---|
| SciFact | 300 | plain | `97224bc` | 0.662 [0.615, 0.707] | 0.879 | about 0.66 |
| SciFact | 300 | english | `ef16caf` | 0.680 [0.636, 0.724] | 0.925 | about 0.66 |
| NFCorpus | 323 | plain | `97224bc` | 0.304 [0.270, 0.338] | 0.236 | about 0.33 |
| NFCorpus | 323 | english | `ef16caf` | 0.317 [0.283, 0.352] | 0.247 | about 0.33 |

With `english`, NFCorpus is 1.3 points below the published value (2.6 with `plain`) and SciFact is
2 points above it.

### Choosing the default, on `dev` only (commit `55d2c32`)

| Dataset | Questions | plain nDCG@10 | english nDCG@10 | Paired difference [95% CI] | Recall@100 difference [95% CI] |
|---|---|---|---|---|---|
| SciFact | 90 | 0.710 | 0.731 | +0.021 [-0.015, +0.060] | +0.056 [+0.011, +0.111] |
| NFCorpus | 97 | 0.274 | 0.287 | +0.013 [-0.008, +0.035] | +0.014 [+0.003, +0.024] |
| FiQA | 194 | 0.241 | 0.245 | +0.004 [-0.018, +0.027] | +0.037 [+0.001, +0.074] |

The rule was written down before any `english` run (decision D69): take `english` if the mean
paired nDCG@10 difference is positive and no dataset's interval lies entirely below zero. The mean
is +0.013, so `english` is now the default (D70). The nDCG@10 gain is small and not significant on
any single dataset; the clearer effect is on Recall@100.

From here on B0 means BM25 with `english`. The B0 rows in the first table above used `plain`.
Against B0 `english`, dense (B1) on `dev` is 0.769 against 0.731 on SciFact and 0.322 against 0.287
on NFCorpus.

## Step 2.4: the first ladder, B0 to B2, on `dev` (commit `e8dc24e`)

B0 is BM25 (`english`), B1 dense (bge-small-en-v1.5), B2 both fused with reciprocal rank fusion
(k = 60). All use the same fixed 400-token chunks. B2 takes 200 chunks from each source, so that
all three rank about 100 documents (the serving default is 50; fixed in advance, not tuned).

| Dataset | Questions | Config | nDCG@10 [95% CI] | MRR@10 | Recall@10 | Recall@100 [95% CI] |
|---|---|---|---|---|---|---|
| SciFact | 90 | B0 BM25 | 0.731 [0.649, 0.808] | 0.707 | 0.819 | 0.944 [0.889, 0.989] |
| SciFact | 90 | B1 dense | 0.769 [0.693, 0.840] | 0.741 | 0.867 | 0.944 [0.889, 0.989] |
| SciFact | 90 | B2 hybrid | 0.788 [0.716, 0.853] | 0.760 | 0.899 | 0.967 [0.922, 1.000] |
| NFCorpus | 97 | B0 BM25 | 0.287 [0.230, 0.345] | 0.486 | 0.093 | 0.209 [0.167, 0.255] |
| NFCorpus | 97 | B1 dense | 0.322 [0.257, 0.386] | 0.506 | 0.095 | 0.245 [0.202, 0.291] |
| NFCorpus | 97 | B2 hybrid | 0.335 [0.273, 0.396] | 0.537 | 0.109 | 0.256 [0.212, 0.304] |
| FiQA | 194 | B0 BM25 | 0.245 [0.202, 0.289] | 0.303 | 0.314 | 0.542 [0.484, 0.599] |
| FiQA | 194 | B1 dense | 0.399 [0.347, 0.453] | 0.479 | 0.459 | 0.671 [0.616, 0.725] |
| FiQA | 194 | B2 hybrid | 0.371 [0.323, 0.420] | 0.444 | 0.455 | 0.673 [0.618, 0.727] |

### Paired differences for B2 (95% paired bootstrap over the same questions)

An interval that contains 0 is not a significant difference.

| Dataset | Comparison | nDCG@10 | Recall@100 | Questions better / worse / same (nDCG@10) |
|---|---|---|---|---|
| SciFact | B2 - B0 | +0.057 [+0.021, +0.092] | +0.022 [+0.000, +0.056] | 26 / 4 / 60 |
| SciFact | B2 - B1 | +0.019 [-0.013, +0.051] | +0.022 [+0.000, +0.056] | 15 / 10 / 65 |
| NFCorpus | B2 - B0 | +0.048 [+0.028, +0.069] | +0.047 [+0.025, +0.076] | 42 / 18 / 37 |
| NFCorpus | B2 - B1 | +0.013 [-0.006, +0.033] | +0.011 [-0.006, +0.030] | 36 / 26 / 35 |
| FiQA | B2 - B0 | +0.126 [+0.100, +0.154] | +0.130 [+0.095, +0.169] | 94 / 12 / 88 |
| FiQA | B2 - B1 | -0.028 [-0.063, +0.006] | +0.002 [-0.028, +0.032] | 49 / 64 / 81 |

### Interpretation

- **SciFact:** hybrid beats BM25 on nDCG@10; its lead over dense, and both Recall@100 gains (at
  ceiling, interval reaching 0), are not significant on 90 questions.
- **NFCorpus:** hybrid beats BM25 on both metrics; it is slightly ahead of dense, but not
  significantly.
- **FiQA:** dense is far stronger than BM25, and fusing the two equally gives no gain over dense
  alone: nDCG@10 is lower (not significantly) and Recall@100 is the same.

So on these three sets hybrid is clearly better than BM25 but not shown to be better than dense
alone. The paired tables and the changed questions come from `ragkit bench report <benchmark>`
(add `--baseline b1-dense` for the second comparison).


## MultiHop-RAG, end to end (step 3.5)

`mh-b2-hybrid` (BM25 + dense with RRF, 256-token chunks, 6 chunks of context, `answer_short_v1`),
OpenAI `gpt-6-luna`, dev split (767 of 2,556 questions, stratified by type). Run
`20261206T111355624992-multihop-rag-mh-b2-hybrid-dev`, commit d914b59, index `v1`
(6,553 chunks from 609 articles). Cost $0.1695 (1,418,613 input and 6,361 output tokens).
A 50-question sample cost $0.0119. Intervals are 95% bootstrap.

The first dev run (`...T105252551572...`, $0.1685) left five questions unanswered: two failed
requests (an empty-message transport error) and three that passed the 60 s limit. Their request
latency on `gpt-6-luna` has a long tail (median 1.4 s, p95 9 s, p99 22 s, maximum 43 s over 762
answers of about 8 tokens), so these were provider stalls. `--retry-failed` asked only those five
again, with the same configuration, and all answered in about 1.3 s. The row above is that merged,
whole run: **n = 767**, **accuracy 0.598 [0.565, 0.632]**, which is the baseline for the later
steps. The first row stays in `runs.jsonl`. The default timeout is now 120 s.

Answers are scored by the benchmark's own rule (a shared word, lowercased); `strict` needs the whole
gold answer. A system abstention counts as the benchmark's "Insufficient Information".

| Query type | n | Accuracy (official) | Strict | Abstained | Hits@10 | Hits@4 | MRR@10 |
|---|---|---|---|---|---|---|---|
| inference | 245 | 0.837 [0.788, 0.882] | 0.833 | 15.9% | 0.853 | 0.706 | 0.546 |
| comparison | 257 | 0.385 [0.327, 0.444] | 0.405 | 52.1% | 0.860 | 0.720 | 0.575 |
| temporal | 175 | 0.377 [0.309, 0.451] | 0.383 | 52.6% | 0.851 | 0.657 | 0.511 |
| null | 90 | 0.989 [0.967, 1.000] | 0.989 | 98.9% right | | | |
| all | 767 | 0.598 [0.565, 0.632] | 0.605 | 39.1% (answerable) | 0.855 | 0.699 | 0.548 |

MAP@10 is 0.259 overall. Always answering "Yes" would score 54.4% on the 432 comparison and temporal
questions of this split, so those two types, at 38%, are **below a constant guess**. The
per-type counts and the inference and temporal figures below the table were read from the first run
(n = 762) and move by under a point in the merged one.

### What fails

- **Abstention, not wrong answers, costs the points.** When the model answers it is mostly right:
  inference 203 of 204, comparison 99 of 123, temporal 66 of 81. But it replies NOT_FOUND on 134 of
  257 comparison, 92 of 173 temporal and 38 of 242 inference questions.
- **Abstentions follow missing evidence.** On abstained questions all the gold articles are among
  the 6 context chunks only 4% (comparison), 9% (temporal) and 0% (inference) of the time; on
  answered ones 65%, 51% and 16%. Hits@10 (any gold fact in the top 10) hides this, because a
  multi-hop question needs every article, and 6 chunks seldom cover two to four of them.
- **Null questions work** (89 of 90 abstained). The one miss, `multihop-0337`, answered "V" for
  Visa's ticker from general knowledge, against the prompt.
- Questions are machine-written and some are noisy: garbled temporal wording (`multihop-2499`), a
  gold "Yes" for a vague "is there consistency" question, gold facts that do not mention the answer
  (`multihop-2222`), and gold answers that are arguable (`multihop-2042`, `multihop-1759`).
  Part of the 5 to 15% of answered-but-wrong comparison and temporal questions is this noise.

Read by hand: 1353, 1758, 2499, 2438, 2222, 0321 (abstained, gold missing or only partly in
context, or noisy), 1759, 2042 (answered, gold arguable), 0824 (correct), 0337 (null, answered).

Not yet tried, and what these numbers suggest: more context chunks or retrieval per source article
for multi-hop questions; a prompt that allows a best-effort Yes/No when some sources are present.

## MTRAG, multi-turn (step 3.6)

Config `mtrag-b2-hybrid` (BM25 + dense fused with RRF, no reranker, 5 passages of context,
`gpt-6-luna`), all four corpora (clapnq, cloud, fiqa, govt; 366k passages), the **full `dev` split**:
33 whole conversations, 251 tasks (33 first turns, 218 later turns; 15 unanswerable).
`mtrag-b2-hybrid-norewrite` is the same with `conversation.enabled: false`: a follow-up is retrieved
as typed, though the answer prompt still sees the two earlier turns. History is the benchmark's
reference turns, not our own earlier answers. Rows: no rewriting `20261206T132828181068`, rewriting
`20261206T142145434347` (the first run `...133154548557` had 1 failed question, re-run with
`--retry-failed`). Differences are paired by task (`ragkit bench compare`), rewriting minus none.

| Metric | Turns | No rewriting | Rewriting | Difference, 95% CI | n |
|---|---|---|---|---|---|
| Recall@5 (passages) | first | 0.595 | 0.595 | +0.000 | 28 |
| Recall@5 (passages) | **later** | **0.282** | **0.334** | **+0.051 [+0.003, +0.100]** | 205 |
| nDCG@5 | first | 0.532 | 0.532 | +0.000 | 28 |
| nDCG@5 | later | 0.261 | 0.317 | +0.055 [+0.013, +0.097] | 205 |
| Answer ROUGE-L | first | 0.225 | 0.210 | -0.015 [-0.041, +0.001] | 29 |
| Answer ROUGE-L | later | 0.154 | 0.190 | +0.036 [+0.018, +0.054] | 207 |
| Answer token recall | later | 0.148 | 0.184 | +0.036 [+0.018, +0.054] | 207 |
| False abstention | first | 0.172 | 0.207 | +0.034 [0.000, +0.103] | 29 |
| False abstention | later | 0.324 | 0.184 | -0.140 [-0.203, -0.077] | 207 |
| Abstains on unanswerable | all | 0.800 | 0.600 | -0.200 [-0.533, +0.133] | 15 |

**The later-turn gap.** Without rewriting a follow-up retrieves at 0.282 Recall@5 against 0.595 for
a first turn (a gap of 0.31). Rewriting lifts later turns by 0.05 and leaves **about 83% of the gap**
(0.334 against 0.595). The Recall@5 gain is only just significant (interval from +0.003); the gains
in nDCG@5, ROUGE-L and false abstention are clearer. First turns are untouched by construction
(the rewriter is skipped when there is no history). Rewriting costs one extra short call per
follow-up: $0.0554 against $0.0479 for 251 tasks (506k against 386k input tokens).

**Two things to note.** (1) A first small run (`--limit 30`, 25 later turns) showed a gain of +0.20
in later-turn Recall@5. On the full split it is +0.05: the 30-task sample overstated it, which is
why a limit run is a smoke test only. (2) Rewriting made the system answer unanswerable questions
more often (abstains on 9 of 15 against 12 of 15). The interval contains zero with n = 15, but the
direction fits the failure below: a rewrite that adds a detail makes the question look answerable.

Scoring is the benchmark's algorithmic part only (token recall, ROUGE-L from the official code,
without citation marks), plus Recall@5 and nDCG@5 over passages; no BERTScore or judge metrics.
Unanswerable tasks are scored by abstaining, not by text overlap.

Read by hand (30-task run, rewritten question then answer): "Vitamin C research" became "history of
vitamin C research involving guinea pigs" (right, recall 1.0); "What about HIV pandemic?" became
"Did the HIV pandemic kill many people?" (right); "What items should I keep?" gained "in the
sheltered rooms designated for use" (right). Failure: "how can I protect myself if I am the
whistleblower" became "...at the Office of the New York State Attorney General press conference",
pulling an irrelevant detail out of the history into the query. Later-turn Recall@5 is still
0.334 with rewriting, so retrieval quality, not rewriting, is now the main limit; the reranker is the
next step.

## B3: cross-encoder reranker (step 4.1)

`b3-rerank.yaml` is B2 (BM25 + dense, RRF) plus `cross-encoder/ms-marco-MiniLM-L-6-v2` over the best
chunk of each of the top 40 documents (`mh-b3-rerank.yaml`: over the 40 candidate chunks, keeping 6
for the prompt). All numbers are on `dev`, retrieval only for BEIR (no cost). Commit `9859331` plus
step 4.1. Differences are B3 minus B2, paired by question (`ragkit bench compare`).

### BEIR ladder, nDCG@10 on dev

| Dataset | B0 BM25 | B1 dense | B2 hybrid | B3 rerank | B3 - B2, 95% CI | n |
|---|---|---|---|---|---|---|
| SciFact | 0.7306 | 0.7688 | **0.7876** | 0.7377 | **-0.050 [-0.087, -0.017]** | 90 |
| NFCorpus | 0.2872 | 0.3224 | **0.3351** | 0.3285 | -0.007 [-0.026, +0.012] | 97 |
| FiQA | 0.2446 | **0.3992** | 0.3710 | 0.3823 | +0.011 [-0.017, +0.041] | 194 |

Recall@10, B2 to B3: SciFact 0.899 to 0.874 (-0.025, interval [-0.078, +0.022]), NFCorpus 0.109 to
0.112, FiQA 0.455 to 0.469; MRR@10: SciFact 0.760 to 0.695 (-0.065 [-0.113, -0.023]), NFCorpus 0.537 to
0.546, FiQA 0.444 to 0.443. Recall@100 of B3 is limited to the 40 documents it was given (SciFact
0.956, NFCorpus 0.182, FiQA 0.606) and is not comparable with B0 to B2.

**Reranking did not help on any of the three: it lowered SciFact significantly and changed
NFCorpus and FiQA by no more than the noise.** The plan expected a gain on most sets. On SciFact 11
of 90 questions lost 0.3 nDCG@10 or more and 2 gained that much. The scores look sane (logits, the
gold document still near the top in most cases) and the step's tests pass, so this reads as the model
and not a defect: a small MS MARCO cross-encoder judges "answers this question" and SciFact asks
whether a passage supports or refutes a scientific claim. Not yet tried: a larger cross-encoder, more
candidates, scoring every chunk of a document and not only the best.

### Latency per question, one question at a time (`--concurrency 1`, RTX 3050 GPU)

| Dataset | B2 retrieval, mean ms | B3 retrieval, mean / p50 / p95 ms | of which rerank, mean ms |
|---|---|---|---|
| SciFact | 76 | 283 / 277 / 297 | 254 |
| NFCorpus | 58 | 263 / 253 / 279 | 237 |
| FiQA | 299 | 326 / 320 / 391 | 218 |

The reranker adds about 220 to 250 ms per question for 40 passages on the GPU. B2's figures were
taken with 4 questions in flight (retrieval only; they would not be higher alone). On the CPU the
same 40 long passages (about 450 tokens) took 6.4 s per question against 0.27 s on the GPU, so a
CPU-only deployment would need fewer candidates, shorter passages or a smaller model. With the
default `--concurrency 4` the questions wait for each other on the model's lock and the measured
time is about four times larger (about 1 s).

### MultiHop-RAG end to end, dev (n = 767, gpt-6-luna, estimated at most $0.2749, cost $0.1796)

| | B2 `mh-b2-hybrid` | B3 `mh-b3-rerank` | B3 - B2, 95% CI |
|---|---|---|---|
| Accuracy (official) | 0.598 | **0.524** [0.489, 0.559] | **-0.074 [-0.110, -0.039]** |
| Inference | 0.837 | 0.739 | |
| Comparison | 0.385 | 0.327 | |
| Temporal | 0.377 | 0.274 | |
| Null (abstained) | 0.989 | 0.989 | |
| False abstention | 0.391 | 0.474 | +0.083 [+0.038, +0.124] |

Every answerable type got worse and the model abstained more often. Hits@10 (0.855) is unchanged by
construction: it is computed on the retrieved candidates, before reranking. The most likely cause is
the one the B2 failure analysis named: a multi-hop question needs chunks from two to four
different articles, and a reranker scoring each chunk against the question alone ranks several
chunks of the one most similar article above the second article's. That is a hypothesis; the
outputs do not record which 6 chunks reached the prompt, so it has not been checked. The fixes the
earlier note named (diversity across articles, query decomposition) are the next steps.
Run IDs: B2 `20261206T111355624992`, B3 `20261206T145156985092`.

## Step 4.1b: reranker diagnosis (dev only; split `all` once, for the bug check)

### 1. Bug check: BM25 top 100 reranked by MiniLM-L-6 on SciFact, split all (n = 300)

| | nDCG@10 |
|---|---|
| BEIR paper, BM25 (Thakur et al. 2021, table 2) | 0.665 |
| BEIR paper, BM25+CE (BM25 top 100 reranked by the MiniLM-L6 cross-encoder) | **0.688** |
| Ours, `b3-bm25-ce` (BM25 `english`, top 100 documents, same cross-encoder, `max_length` 512) | **0.694** [0.649, 0.738] |

Source: arXiv 2104.08663 v4, table 2, read at <https://arxiv.org/html/2104.08663v4>. Ours is 0.6
points above, inside the 2-point limit, so the reranker code (query and passage order, truncation,
title as part of the passage) is not the cause of B3's lower score. The paper's text does not name the
checkpoint in the sentence read; that it is `ms-marco-MiniLM-L-6-v2` was not checked. Run
`20261206T152232388824`. The runner allows split `all` for a reranker only for this config (BM25 alone,
100 candidates).

### 2. Larger rerankers on the BEIR dev sets, B3 against B2 (nDCG@10, paired, half precision on the GPU)

| Dataset (n) | B2 | MiniLM-L6 (4.1) | bge-reranker-base | bge-reranker-v2-m3 |
|---|---|---|---|---|
| SciFact (90) | 0.788 | 0.738, -0.050 [-0.087, -0.017] | 0.756, -0.031 [-0.071, +0.007] | **0.798, +0.011 [-0.030, +0.053]** |
| NFCorpus (97) | 0.335 | 0.329, -0.007 [-0.026, +0.012] | 0.295, **-0.040 [-0.066, -0.017]** | 0.329, -0.006 [-0.028, +0.015] |
| FiQA (194) | 0.371 | 0.382, +0.011 [-0.017, +0.041] | 0.362, -0.009 [-0.040, +0.023] | **0.443, +0.072 [+0.042, +0.103]** |

Rerank time per question for 40 passages, one question at a time, RTX 3050 (MiniLM in fp32, the two
BGE models in fp16): MiniLM about 0.22-0.25 s, bge-reranker-base 0.50-0.83 s, bge-reranker-v2-m3
1.3-1.7 s (FiQA mean 1281 ms, p95 total 3070 ms). Only v2-m3 is not worse than B2 on any set, and it
is clearly better on FiQA; on SciFact and NFCorpus it is level with B2. Run IDs: SciFact
`20261206T154820246812`, NFCorpus `20261206T155203133077`, FiQA `20261206T161238699286` (base:
`...T153540256220`, `...T153747545983`, `...T154135187938`).

### 3. MultiHop-RAG end to end, dev (n = 767, gpt-6-luna), the cap and the reranker

`generation.max_chunks_per_doc: 2` passes over a document's third and later chunks when the prompt
is filled (the ranking is untouched, so the reranker keeps all 40 candidates for the cap to choose
from). Estimated at most $0.2749 per run; spent $0.1804, $0.1232, $0.1804, $0.1276 (total $0.6116).
The retrieval metrics (hits@10 0.855, MRR@10 0.548) are the same in all four runs by construction.

| Run | Accuracy | False abstention | Comparison | Inference | Temporal | Null |
|---|---|---|---|---|---|---|
| B2 | 0.602 | 0.390 | 0.389 | 0.837 | 0.389 | 0.989 |
| B2 + cap 2 | 0.665 | 0.297 | 0.506 | 0.849 | 0.474 | 0.989 |
| bge-reranker-v2-m3 | 0.688 | 0.275 | 0.556 | 0.902 | 0.429 | 0.989 |
| bge-reranker-v2-m3 + cap 2 | **0.743** | **0.210** | 0.638 | 0.922 | 0.520 | 0.989 |

Paired differences in accuracy, with 95% intervals:

| Difference | All | Comparison | Inference | Temporal |
|---|---|---|---|---|
| B2 + cap - B2 | +0.063 [+0.037, +0.089] | +0.117 [+0.070, +0.163] | +0.012 [-0.024, +0.049] | +0.086 [+0.011, +0.160] |
| reranker - B2 | +0.086 [+0.056, +0.116] | +0.167 [+0.105, +0.226] | +0.065 [+0.020, +0.110] | +0.040 [-0.040, +0.120] |
| reranker + cap - B2 | **+0.141 [+0.110, +0.172]** | +0.249 [+0.191, +0.307] | +0.086 [+0.041, +0.131] | +0.131 [+0.046, +0.217] |
| reranker + cap - B2 + cap | +0.078 [+0.051, +0.106] | +0.132 [+0.082, +0.183] | +0.073 [+0.024, +0.122] | +0.046 [-0.023, +0.114] |
| reranker + cap - reranker | +0.055 [+0.034, +0.076] | +0.082 [+0.043, +0.125] | +0.020 [-0.004, +0.049] | +0.091 [+0.034, +0.149] |

### The crowding hypothesis, from the chunks that reached the prompt (answerable questions, n = 677)

| Run | Distinct articles in the 6 chunks (mean) | All gold articles present | Share of gold articles present |
|---|---|---|---|
| B2 | 3.26 | 24.7% | 0.590 |
| B2 + cap 2 | 4.20 | 37.1% | 0.673 |
| bge-reranker-v2-m3 | 3.14 | 37.2% | 0.676 |
| bge-reranker-v2-m3 + cap 2 | 4.12 | 49.8% | 0.752 |

(`ragkit bench context RUN...`; run IDs `20261206T161906850498`, `...T162420179822`,
`...T162833240448`, `...T164215454911`.)

- **Crowding is real in B2:** six chunks cover only 3.3 articles on average, and the full set of gold
  articles is in the prompt for a quarter of the questions. Capping at 2 raises the articles to 4.2
  and the complete-gold rate to 37%, and accuracy by 6.3 points (comparison +11.7, temporal +8.6).
- **It is not why the MiniLM reranker lost.** The v2-m3 reranker does not spread the context any wider
  than B2 (3.14 against 3.26 articles); it gains because it puts the gold articles in the prompt more
  often (37% against 25%). The cap adds to it, since the two act on different things: the reranker on
  which chunks are relevant, the cap on how many come from one article. The MiniLM run (4.1) has no
  logged context, so the hypothesis cannot be checked for it; its cause stays unknown (a weaker model
  is the plain reading, given it also lost on SciFact).
- Even the best run has all gold articles in the prompt for half the questions. The cap is a coarse
  tool; query decomposition (one search per hop) is the untried next step.
- Only one cap value (2) and one answer model were tried, on dev only. The cap changes the prompt, not
  the retrieval metrics, so the BEIR benchmarks are unaffected by it.

## Step 4.2: abstention threshold (dev only, no LLM calls, cost $0)

The pipeline now abstains without calling the LLM when the best reranker score is below
`generation.abstain_threshold` (needs a reranker; refused without one). The label is
"unanswerable", the score is the best score of `BAAI/bge-reranker-v2-m3` (a probability from 0 to 1)
over the 40 candidates, and a question with nothing retrieved always abstains.
`ragkit eval calibrate-abstention` sweeps it on the dev split; the whole calibration uses retrieval
and the reranker only. Plots: `docs/figures/abstention-multihop-rag.svg`,
`docs/figures/abstention-mtrag.svg` (precision against recall on the left; recall, precision and
false abstention against the threshold on the right).

### MultiHop-RAG dev (n = 767, 90 null queries)

![MultiHop-RAG](figures/abstention-multihop-rag.svg)

The scores separate the null queries well: median best score 0.015 for null queries against 0.901
for answerable ones, and the chance that a random null query scores below a random answerable one
(AUROC) is 0.991. The last column replays the finished end-to-end run
`20261206T164215454911` (v2-m3 with the cap, accuracy 0.743) with the gate in front of it: a question
the gate abstains on is right if it is a null query, wrong if not; the others keep their result.

| Threshold | Abstained | Null queries caught | Abstentions that are right | Answerable given up | Replayed accuracy |
|---|---|---|---|---|---|
| none | 0 | 0% | n/a | 0.0% | 0.743 |
| 0.0153 | 47 | 51% | 98% | 0.1% | 0.743 |
| 0.0316 | 60 | 64% | 97% | 0.3% | 0.743 |
| **0.0462 (chosen)** | 68 | **72%** | 96% | 0.4% | 0.742 |
| 0.0533 | 70 | 73% | 94% | 0.6% | 0.741 |
| 0.1220 | 94 | 90% | 86% | 1.9% | 0.734 |
| 0.1948 | 107 | 98% | 82% | 2.8% | 0.730 |
| 0.4056 | 141 | 99% | 63% | 7.7% | 0.704 |
| 0.9043 | 434 | 100% | 21% | 50.8% | 0.449 |

**Operating point: 0.046**, the highest threshold that gives up on at most 0.5% of the answerable
questions. The sweep says plainly what the gate is for. The LLM already abstains on 89 of the 90 null
queries on its own, so the gate cannot raise accuracy here: accuracy only falls as the threshold
rises (0.743, 0.742 at 0.046, 0.730 at 0.195). What it gives is the 68 questions (9%) answered
without an LLM call, 65 of them null queries the model would have refused anyway, and a guard
against a model that would have answered one. A higher threshold (0.12 to 0.2) catches more null
queries and costs accuracy for the same model; the choice here favours not hurting answerable
questions. A model that abstains less reliably than gpt-6-luna would justify a higher one.

### MTRAG dev (n = 251, 15 unanswerable), the same reranker, follow-ups searched as asked

![MTRAG](figures/abstention-mtrag.svg)

The reranker score does **not** separate MTRAG's unanswerable tasks (AUROC 0.574; 0.56 on 4 first
turns, 0.61 on 11 later turns): their median best score is 0.676 against 0.893. Their questions are
about topics the corpus covers, only the specific answer is missing, so passages look relevant to
the reranker. At 0.046 the gate catches 1 of the 15 and gives up on 5.9% of the answerable tasks:
0 of 29 first-turn ones, but 14 of 207 later-turn ones (6.8%). Calibration has no LLM, so a
follow-up is searched as asked and not rewritten, which lowers its scores; the real pipeline
rewrites it first (step 3.6), so the later-turn cost is probably lower than measured, but that
cannot be measured here without paid calls.

**What the threshold is and is not.** It catches questions with no relevant passage (MultiHop-RAG's
null queries). It does not catch a question whose topic is in the corpus but whose answer is not
(MTRAG's unanswerable tasks); those stay with the model's own `NOT_FOUND`, which abstained on 80%
of them without rewriting (0.60 with it, n = 15, see the MTRAG section above). The value is for
the reranker it was measured with; another model's scores mean something else.

## Step 4.3: citation verification (MultiHop-RAG dev, 50 questions, local models, cost $0)

**These numbers show that the verification path works. They are not quality results.** The answers
and the `llm-judge` verdicts come from llama3.2 (about 3B) through Ollama, which often replies with
a bare name and citations (`Google [1][2][3].`) although `answer_v1` asks for cited sentences.
Retrieval is B2 with `max_chunks_per_doc: 2`; configs `configs/bench/mh-verify-*.yaml`.

Faithfulness is the share of sentences the checker calls supported: `before` for the first answer,
`after` for what is returned. Each checker scores its own policy, so `after` rising is expected and
says nothing about whether the checker is right.

| Checker, policy | Faithfulness before | after | Answered (of 50) | Correct answers lost | Failed |
|---|---|---|---|---|---|
| none (baseline) | - | - | 27 | - (accuracy 0.32, 16 correct) | 0 |
| NLI, flag | 0.138 (n=27) | 0.622 (n=6) | 6 | 10 | 0 |
| NLI, remove | 0.138 | 1.000 (n=6) | 6 | 10 | 0 |
| NLI, regenerate | 0.138 | 1.000 (n=6) | 6 | 8 | 0 |
| llm-judge, flag | 0.560 (n=21) | 0.784 (n=15) | 15 | 1 | 6 |
| llm-judge, regenerate | 0.560 | 0.861 (n=12) | 12 | 1 | 7 |

- `before` is taken from the `flag` run of each checker (same first answers). The `regenerate` rows
  in `eval/results/runs.jsonl` show a higher `faithfulness_before` (0.278, 0.876): they left out the
  questions whose second reply was NOT_FOUND. Fixed after those runs.
- Failed: the judge returned a different number of verdicts than sentences. It was 16 and 17 of 50
  before the request stated the count (runs of 12:15 and 12:19 UTC), 6 and 7 after.
- The checkers disagree: on the 40 sentences both judged, they agree on 21. The judge accepted 23,
  NLI accepted 5 of those. Neither is validated; step 4.4 builds the validated judge.
- NLI rejects the bare-name answers (a name is not a claim it can entail; the port gives the checker
  no question) and scores each source alone, so a sentence that needs two sources cannot pass.
- Under every policy an answer with no supported sentence becomes not found. That is where the
  correct answers are lost.
- A paid measurement is configured (`mh-verify-openai.yaml`, gpt-6-luna, 50 questions, estimated at
  most $0.05) and has not been run.

## Step 4.4: LLM judge, local checks (cost $0)

The local judge (llama3.2) is not validated; the kappa of the paid judge is in the next section.

- Labelling form: 50 MultiHop-RAG dev answers in `data/labels/multihop-dev-v1.md` (not committed: it
  holds dataset text). 25 full-sentence llama3.2 answers (46 sentences) and 25 gpt-6-luna answers of
  the cap-2 run, 4 of the 50 abstentions. Types: 20 comparison, 17 inference, 11 temporal, 2 null
  (the systems rarely answer null questions, so there are few to grade).
- llama3.2 as judge on the 50-question llama3.2 run: correct (score 2) 0.548, faithfulness 0.643,
  no grade for 8 of 50 (it returned several verdicts for one sentence). It runs; it is not a judge to
  trust.
- `eval judge-agreement` was run once on random made-up labels, outside the repository, to check the
  command end to end (kappa about 0, as random labels should give). Not recorded.

### Milestone paid run (estimate made before it was approved): gpt-6-luna as generator, verifier and judge

| Part | Estimated, at most |
|---|---|
| 50 dev questions, `answer_v1`, verifier `llm-judge` flag | $0.050 |
| The same 50 without a verifier | $0.023 |
| Judge over both runs | $0.020 |
| Judge over the 50 labelled answers (the kappa) | $0.012 |
| Total | about $0.11 |

## End of week 4: gpt-6-luna as generator, verifier and judge (MultiHop-RAG dev, cost $0.036)

### Judge against the human labels (50 answers, one labeller; 4 abstentions scored by rule)

| Score | n | Agreement | Cohen's kappa (95% CI) |
|---|---|---|---|
| Correctness (0/1/2) | 46 answers | 0.804 | 0.597 (0.360 to 0.813) |
| Faithfulness (supported or not) | 46 sentences | 0.783 | 0.552 (0.284 to 0.775) |

- Agreement is moderate, with wide intervals.
- **The correctness judge is lenient on partial answers.** It never gave a 1 where the person did:
  8 of the 9 disagreements are person 1, judge 2 (7 of them on the long llama3.2 answers). It called
  35 of the 46 correct, the person 28, so `judge_correct` overstates by about 15 points on this mix.
- Faithfulness errors go both ways equally (5 and 5): no visible bias in the average.
- One label was corrected by the labeller before any judge output existed (L42, 2 to 0).

### The verifier (llm-judge, flag) on 50 questions, `answer_v1`, cap 2

| | No verifier | Verifier | Paired difference (95% CI) |
|---|---|---|---|
| Answered | 31 | 22 | |
| Gold answer present (`strict_accuracy`, no judge) | 0.66 | 0.50 | -0.16 (-0.28 to -0.06) |
| Judged correct (`judge_correct`) | 0.62 | 0.48 | -0.14 (-0.26 to -0.04) |
| Judged faithfulness of what was answered | 0.78 (n=31) | 0.86 (n=22) | not paired |

- The verifier turned 8 answers into not found; the judge calls 6 of those 8 correct.
- The verifier's own faithfulness (0.544 before, 0.742 after) is much stricter than the judge's.
- The benchmark's official `accuracy` (0.20 to 0.22) wants a bare answer and does not apply to full
  sentences.
- Judge and generator are the same model.

## Step 5.2: pgvector against FAISS (SciFact dev, B2, 90 questions, cost $0)

PostgreSQL 17 with pgvector in Docker on the development machine; commit f4a7124.

| Vector store | nDCG@10 | MRR@10 | Recall@10 | Recall@100 | Retrieval per question, mean |
|---|---|---|---|---|---|
| FAISS | 0.788 [0.716, 0.853] | 0.760 | 0.899 | 0.967 | 105 ms |
| pgvector (planner's choice) | 0.788 [0.716, 0.853] | 0.760 | 0.899 | 0.967 | 324 ms |
| pgvector, HNSW forced | 0.788 [0.716, 0.853] | 0.760 | 0.899 | 0.967 | 182 ms |

- Paired difference to FAISS is 0 on all 90 questions; the top 100 documents were the same, in the
  same order, in the planner's-choice run.
- At this size (6,366 chunks) the planner uses the HNSW index for k=10 but scans exactly for k=200,
  which B2 asks for. So the planner's-choice row checks the store, not approximate search.
- Chunk-level recall of HNSW against an exact scan, same 90 questions: 0.998 at k=10, 0.998 at k=200.
- The latencies are single runs, not a performance measurement. The forced row (planner settings
  passed in the connection string) is not in `runs.jsonl`: its configuration is the second row's.

## Step 5.3: compose stack from a fresh clone (local llama3.2 on CPU, cost $0)

A pipeline check, not a quality result. Three README commands on a clean clone; image 1.72 GB.

- `/readyz` 200; both sample documents ingested by the worker; two questions answered with a
  citation, one unrelated question answered "not found".
- With the database stopped: `/readyz` 503, `/healthz` 200; ready again after it restarted.
- Running the worker again: 0 new, 2 unchanged.
