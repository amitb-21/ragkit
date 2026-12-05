# ragkit — progress log

Repo: https://github.com/amitb-21/ragkit (branch `main`)
Owner: Amit Kumar Behera
Design: `docs/design/rag_system.pdf` + `rag_system.tex` · Plan: `docs/IMPLEMENTATION_PLAN.md`
Rules for the coding assistant: `CLAUDE.md` · Decisions log: `docs/decisions.md` (D1–D51 so far)

Last updated: 2026-12-05

## Where we are

**Phase 1 is done (steps 0.1–1.6). Step 2.1 (evaluation schema, metrics, statistics) is next.**

| Step | What | Status | Commit |
|---|---|---|---|
| 0.1 | Repo skeleton and CI | done | — |
| 0.2 | Configuration (YAML + `RAG__*` env, secrets env-only) | done | — |
| 0.3 | Models, ports, registry, fakes | done | — |
| 1.1 | Loaders with sections and blocks (PDF page-merge) | done | — |
| 1.2 | Chunkers: fixed baseline and structure-aware | done | merge follow-up `c62e5ec` |
| — | Design doc: 12 mismatches fixed, D1 aligned with D16 | done | `f009a05` |
| 1.3 | Embedder (bge-small), cache, per-model presets, per-collection embedder, index-metadata store | done | `4486dd1` |
| 1.4 | Vector stores (memory + FAISS), SQLite metadata store, embedder binding on add | done | `4607e3b` |
| 1.4 fix | Memory store rejects a configured path (sharing files with FAISS could delete rows) | done | `1ee2070` |
| 1.5 | BM25 keyword index; bm25s (lucene) oracle, scores compared up to the (k1+1) factor | done | `9440c9b` |
| 1.6 | Ingest and search from the CLI, query-side embedder check, BM25 rebuilt on start-up | done | `step 1.6` |
| 2.1 | Evaluation schema, metrics and statistics | **next** | — |

Test count after 1.6: 535 passing in the default run (7 slow/network tests excluded).
mypy strict on 53 files. The vector contract suite passes for both the memory store and FAISS (27 tests each).

## Instructions already given for upcoming steps

- **1.5 (done):** used `bm25s` with `method="lucene"` as the test oracle. rank-bm25 uses a different IDF formula.
  - If bm25s drops the (k1+1) factor, compare scores up to that constant and compare rankings exactly.
  - Use the same tokenisation on both sides.
  - Lucene IDF `ln(1 + (N-n+0.5)/(n+0.5))`, k1 = 0.9, b = 0.4.
- **1.6 (done):** ingestion calls `save()` after each batch. Wire the query-side embedder check and the bind call from the pipeline. Rebuild the in-memory BM25 index from the chunk store on start-up.

## Learning mode (from Step 2.1)

Amit writes the core RAG algorithms. Claude Code writes the tests and function signatures only (bodies raise `NotImplementedError`), commits and stops, then reviews Amit's implementation. This covers recall@k, nDCG, MRR, RRF, MMR, abstention and the citation check.
Claude Code still does the plumbing (config, CLI, API, Docker, connectors).
BM25 was built by Claude Code. Suggested: Amit re-implements it on a practice branch against the same tests.

## Design-doc updates owed (batch after Step 1.6)

- §6.2: `VectorStore.upsert(..., embedder=<fingerprint>)` (required keyword), and the port has `save()`.
- §10.1: FAISS filtering runs inside the search through an ID selector. Remove "over-fetch and post-filter".
- §10.1: closed ACL. A chunk with no ACL key, or an empty list, never matches an ACL filter.
- §10 / §8.3: crash recovery. On open, orphan rows or vectors are dropped, and re-ingestion repairs them.
- §6.2: the port also has `list_chunks(index)` and `check_embedder(index, fingerprint)` (D47).
- §10.3: the in-memory BM25 index is rebuilt from the chunk store on start-up; it is our own implementation, with `bm25s` only as a test oracle.

After each design update: replace both files in `docs/design/` and commit.

## Key decisions so far (full list in decisions.md)

- Python 3.12 via uv. Torch comes from the PyTorch CPU index. Set `UV_HTTP_TIMEOUT=300` if the download times out.
- Embedder: `bge-small-en-v1.5` (384-dim, max_seq_length 512, CPU).
  - Five presets, checked against the Hugging Face hub.
  - A known model name brings its own preset. An unknown model must state `dim` and starts with no prefixes.
  - A collection override replaces the whole embedder section.
- `trust_remote_code` is off by default.
  - nomic fails to load until it is set explicitly, then needs a pinned 40-char commit hash, and loading logs a warning.
- Cache key: model ID, dim, role, that role's prefix, normalize, text.
- Each index is bound to its embedder fingerprint. A mismatch fails with a "re-index" error.
- Chunking:
  - `merge_small: siblings`.
  - Overlap is capped at `overlap_tokens`.
  - Keep-together units are capped by `keep_together_max_tokens`.
  - `max_tokens + 64 <= max_seq_length`.
- Vector stores: FAISS (`IndexIDMap` over `IndexFlatIP`) now, pgvector in Step 5.2. Switching is one config line, and the same contract suite passes on both.
- Evaluation uses public benchmarks only: BEIR (SciFact, NFCorpus, FiQA), MultiHop-RAG, FRAMES, CRAG, LegalBench-RAG, MTRAG.
  - Frozen splits: seeded 30% dev, stratified by category where the benchmark has categories.

## Open items for Amit

- [ ] **Check CI.** Open the GitHub Actions tab and confirm the latest run is green. Claude Code can't see CI (`gh` isn't installed). The CI install changed to CPU torch in 1.3, and it has never been confirmed.
- [ ] Decide how Step 2.1 commits tests that fail until the algorithms are written (`CLAUDE.md` wants all four checks green).
- [ ] Known limitation: opening the FAISS store while another process is ingesting can drop chunks that are not yet saved (the crash-recovery step treats them as orphans). Until fixed, don't search during an ingest.
- [ ] Watch for a flaky test: `test_rendered_markdown_parses_back_to_the_same_blocks` failed once during Step 1.6 (output not captured) and then passed in 11 full runs and 20 runs of its file. Cause unknown.
- [ ] Replace the design PDF/.tex in the repo after the post-1.6 design update.

## Roadmap (weeks)

1. Ingestion and retrieval core (0.x, 1.x): **in progress**
2. Evaluation and first benchmark: metrics and bootstrap CIs, BEIR adapter and frozen splits, baselines, hybrid RRF
3. Generation and API: LLM client (Ollama), citations, pipeline, FastAPI, MultiHop-RAG, multi-turn and MTRAG
4. Answer quality: cross-encoder reranker, abstention, citation verification, LLM judge (kappa)
5. Persistence and deployment: incremental ingestion, pgvector, Docker/compose
6. Streaming, caching, observability, CI gate
7. Connectors I
8. Connectors II and freshness
9. Full benchmark suite, cross-refs and keep-together, chunking comparison, ladder B0–B5
10–11. Diagnose and improve (two cycles, ANN study, chunk-size sweep, injection set)
12. Final runs and write-up

After v1: more document formats (V.1) and the bounded SQL route for table questions (V.2).

## Portfolio context

ragkit is project 1 of 8. The projects are built one at a time, none optional, and the next starts only after this one is finished:
RAG QA system (this one), order & payments backend, Bharat-τ, SIH26092 scheme matching, collaborative editor,
search engine, SIH26117 workbench, and the Raft KV store + API gateway.
