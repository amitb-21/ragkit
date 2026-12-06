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
`gpt-6-luna`), all four corpora (clapnq, cloud, fiqa, govt; 366k passages), `dev` split of 33
whole conversations, **`--limit 30` tasks** (25 later turns, 5 first turns; 5 of the 30 are
unanswerable). `mtrag-b2-hybrid-norewrite` is the same with `conversation.enabled: false`: a
follow-up is retrieved as typed, though the answer prompt still sees the two earlier turns. History
is the benchmark's reference turns, not our own earlier answers. Commit `aacb2f7` plus step 3.6.
Paired by task (`ragkit bench compare`), difference is rewriting minus no rewriting.

| Metric | Turns | No rewriting | Rewriting | Difference, 95% CI | n |
|---|---|---|---|---|---|
| Recall@5 (passages) | first | 0.500 | 0.500 | +0.000 | 4 |
| Recall@5 (passages) | **later** | **0.210** | **0.407** | **+0.197 [+0.097, +0.303]** | 25 |
| nDCG@5 | later | 0.217 | 0.412 | +0.195 [+0.077, +0.317] | 25 |
| Answer ROUGE-L | later | 0.121 | 0.232 | +0.111 [+0.060, +0.171] | 25 |
| Answer token recall | later | 0.131 | 0.235 | | 25 |
| False abstention | later | 0.320 | 0.040 | -0.280 [-0.480, -0.080] | 25 |

Later-turn gap: without rewriting a follow-up retrieves at 0.21 Recall@5, **less than half** the
0.50 of a first turn; with rewriting 0.41 (first turns have only 4 tasks with evidence, so their
0.50 has a very wide interval, [0.13, 0.88]). Rewriting closes about two thirds of the gap here.
It costs one extra short call per follow-up: $0.0072 for the rewriting run against $0.0061 without
(30 tasks, 61k against 45k input tokens). Unanswerable tasks: both runs abstain on all 5.

Scoring is the benchmark's algorithmic part only (token recall, ROUGE-L from the official code,
without citation marks), plus Recall@5 and nDCG@5 over passages. No BERTScore or judge metrics.
**n = 30 is a smoke run, not a result**; the intervals are wide and by-domain or by-answerability
cells have 1 to 13 tasks. The full dev split (and test, once) is for a later step.

Read by hand (rewritten question, then answer): "Vitamin C research" became "history of vitamin C
research involving guinea pigs" (right, recall 1.0); "What about HIV pandemic?" became "Did the HIV
pandemic kill many people?" (right); "What items should I keep?" gained "in the sheltered rooms
designated for use" (right). Failure: "how can I protect myself if I am the whistleblower" became
"...at the Office of the New York State Attorney General press conference", which pulled an
irrelevant detail out of the history into the query (Recall@5 0.5). Rewriting also leaves 5 first
turns alone; 40% of first turns are still falsely abstained, in both runs.
