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
