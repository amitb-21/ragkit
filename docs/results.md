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
