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

