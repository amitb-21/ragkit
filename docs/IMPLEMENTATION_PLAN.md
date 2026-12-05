# ragkit — Implementation Plan for Claude Code

This plan turns `docs/design/rag_system.pdf` into working code, one verifiable step at a time.
Claude Code follows `CLAUDE.md`: write the tests first, implement, run the full check, run the
step's verification, report, and stop.

**Corpus decision:** development and evaluation use public benchmark datasets, not a hand-written
question set. Week 1–2 use BEIR SciFact (small, fast); later weeks add MultiHop-RAG, FRAMES,
CRAG and LegalBench-RAG. Markdown and HTML loading is tested with fixture files.

---

## Contents

1. How to use this plan
2. Full project structure
3. Tech stack and versions
4. Phase 0 — Setup (start of week 1)
5. Phase 1 — Ingestion and retrieval core (week 1)
6. Phase 2 — Evaluation and first benchmark (week 2)
7. Phase 3 — Generation and API (week 3)
8. Phase 4 — Answer quality (week 4)
9. Phase 5 — Persistence and deployment (week 5)
10. Phase 6 — Streaming, caching, observability, CI gate (week 6)
11. Phase 7 — Connectors I (week 7)
12. Phase 8 — Connectors II and freshness (week 8)
13. Phase 9 — Full benchmark suite and baseline ladder (week 9)
14. Phase 10–11 — Diagnose and improve (weeks 10–11)
15. Phase 12 — Final runs and write-up (week 12)
16. After v1 — more formats and table questions
17. Reference numbers for sanity checks
18. Core modules you must be able to explain

---

## 1. How to use this plan

**Each step has the same parts:**

- **Goal** — what exists after the step.
- **Design** — sections of `rag_system.pdf` to read first.
- **Build** — files to create or change.
- **Tests first** — tests Claude Code writes before the implementation.
- **Verify** — commands to run and the output to expect.
- **Done when** — the acceptance criteria.

**Prompt to give Claude Code for each step:**

```
Do Step X.Y from docs/IMPLEMENTATION_PLAN.md. Follow CLAUDE.md exactly:
tests first, then implementation, then the full check and the step's Verify commands.
Show me the results and stop.
```

For large steps (marked **[plan mode]**), ask Claude Code to propose its plan first and approve
it before any code is written.

**Your checks after each step (5 minutes):**

1. Run the full check yourself: `uv run pytest -q` and `uv run ruff check .`.
2. Run the step's Verify commands yourself and compare with the expected output.
3. Read the diff. For steps that touch a core module (Section 18), read the code until you can
   explain it without notes.
4. Commit only when all of the above pass.

**If a step goes wrong:** `git restore .` (or `git reset --hard` to the last step's commit), then
ask Claude Code to retry with the error output pasted in.

---

## 2. Full project structure

The final repository after week 12. Files are created step by step; the step that creates each
file is given in brackets.

```
ragkit-project/
├── CLAUDE.md                              # rules for Claude Code                      [0.1]
├── README.md                              # what, quick start, results, limitations     [0.1, 12.2]
├── pyproject.toml                         # deps, extras, tool config (ruff, mypy, pytest) [0.1]
├── uv.lock                                # locked dependency versions                   [0.1]
├── .python-version                        # 3.12                                         [0.1]
├── .gitignore                             # data/, .env, .venv, indexes, results outputs [0.1]
├── .env.example                           # names of required secrets, no values         [0.1]
├── .pre-commit-config.yaml                # ruff + mypy on commit                        [0.1]
│
├── .github/workflows/
│   ├── ci.yml                             # lint, types, unit/property/contract tests    [0.1]
│   └── eval-gate.yml                      # retrieval metrics vs main on PRs             [6.4]
│
├── configs/
│   ├── base.yaml                          # default full configuration                   [0.2]
│   ├── experiments/                       # one YAML per experiment (overrides base)     [2.4+]
│   └── bench/
│       ├── b0-bm25.yaml                   # baseline ladder configs                      [2.3, 9.4]
│       ├── b1-dense.yaml
│       ├── b2-hybrid.yaml
│       ├── b3-rerank.yaml
│       ├── b4-structure.yaml
│       └── b5-full.yaml
│
├── ragkit/
│   ├── __init__.py
│   ├── models.py                          # Document, Section, Block, Chunk, ScoredChunk, Query, Answer [0.3]
│   ├── ports.py                           # Protocols: Loader, Chunker, Embedder, VectorStore, ... [0.3]
│   ├── registry.py                        # @register, create(), entry-point plugins     [0.3]
│   ├── config.py                          # pydantic-settings models, YAML + env, config hash [0.2]
│   ├── ids.py                             # stable IDs, content hashing                  [0.3]
│   ├── tokenize.py                        # token counting with the embedder's tokenizer [1.2]
│   ├── pipeline.py                        # RAGPipeline: retrieve → rerank → generate → verify [3.3]
│   ├── conversation/
│   │   ├── sessions.py                    # SessionStore (SQLite / Redis), per-user, TTL  [3.6]
│   │   └── condense.py                    # follow-up → standalone question               [3.6]
│   ├── tables/                            # bounded SQL route (after v1)
│   │   ├── loader.py                      # CSV/Excel → DuckDB, schema with descriptions  [V.2]
│   │   ├── router.py                      # text / table / both                           [V.2]
│   │   ├── sql_tool.py                    # generate, validate (sqlglot), run read-only   [V.2]
│   │   └── grounding.py                   # numbers in answer must come from result rows  [V.2]
│   ├── cli.py                             # ragkit ingest | search | ask | eval | bench  [1.6+]
│   │
│   ├── ingest/
│   │   ├── loaders/
│   │   │   ├── markdown.py                # headings → sections, blocks                 [1.1]
│   │   │   ├── html.py                    # main content, h1–h4, p/ul/table/pre blocks  [1.1]
│   │   │   ├── pdf.py                     # pypdf, page numbers                          [1.1]
│   │   │   └── plaintext.py               # used by benchmark adapters                   [1.1]
│   │   ├── chunkers/
│   │   │   ├── fixed.py                   # fixed-window baseline                        [1.2]
│   │   │   └── structure_aware.py         # pack whole blocks, split only oversize       [1.2]
│   │   ├── manifest.py                    # content hash per document                    [5.1]
│   │   └── pipeline.py                    # incremental, idempotent ingestion            [1.6, 5.1]
│   │
│   ├── embed/
│   │   ├── sentence_transformers.py       # local embedder                               [1.3]
│   │   ├── openai_compat.py               # API embedder (optional)                      [1.3]
│   │   ├── cache.py                       # SQLite cache keyed by sha256(model, text)    [1.3]
│   │   └── fake.py                        # deterministic FakeEmbedder for tests         [0.3]
│   │
│   ├── stores/
│   │   ├── vector/
│   │   │   ├── faiss_store.py             # Flat first; IVF, HNSW later                  [1.4, 10.3]
│   │   │   ├── pgvector_store.py          # PostgreSQL + pgvector                        [5.2]
│   │   │   └── memory_store.py            # brute force, for tests                       [1.4]
│   │   ├── keyword/
│   │   │   ├── bm25.py                    # your own BM25 (inverted index)               [1.5]
│   │   │   └── postgres_fts.py            # optional                                     [5.2]
│   │   └── metadata.py                    # SQLite chunk text + metadata                 [1.4]
│   │
│   ├── retrieve/
│   │   ├── hybrid.py                      # dense + BM25 in parallel                     [2.4]
│   │   ├── fusion.py                      # RRF (+ weighted fusion for comparison)       [2.4]
│   │   ├── rerank.py                      # cross-encoder                                [4.1]
│   │   ├── mmr.py                         # diversity                                    [10.x]
│   │   ├── xref.py                        # cross-reference map + expansion              [9.2]
│   │   └── transforms.py                  # rewrite, multi-query, HyDE, decomposition    [10.x]
│   │
│   ├── generate/
│   │   ├── prompts/answer_v1.txt          # versioned prompt files                       [3.2]
│   │   ├── context.py                     # numbering, token budget, ordering            [3.2]
│   │   ├── llm/
│   │   │   ├── base.py                    # retries, backoff, semaphore, token + cost    [3.1]
│   │   │   ├── openai_compat.py           # hosted APIs, vLLM, Ollama                    [3.1]
│   │   │   └── fake.py                    # FakeLLM for tests                            [0.3]
│   │   ├── citations.py                   # parse [n], reject invalid                    [3.2]
│   │   └── verify.py                      # claim-level support check                    [4.3]
│   │
│   ├── connectors/
│   │   ├── base.py                        # Connector, SourceItem, Change, CredentialStore [7.2]
│   │   ├── web.py                         # crawler: sitemap, robots.txt, rate limit     [7.3]
│   │   ├── git.py                         # repository docs                              [7.4]
│   │   ├── openapi.py                     # one doc per endpoint                         [7.4]
│   │   ├── gdrive.py  /  confluence.py    # OAuth connector (pick one)                   [8.2]
│   │   ├── browser.py                     # saved-session Playwright connector           [8.5]
│   │   ├── credentials.py                 # encrypted credential store                   [8.1]
│   │   ├── scheduler.py                   # sync jobs, locks, cursors                    [7.5]
│   │   ├── freshness.py                   # pre-answer version check                     [8.4]
│   │   └── live.py                        # live search at question time                 [8.6]
│   │
│   ├── cache/  memory.py  redis.py        # retrieval/answer caches                      [6.2]
│   ├── obs/    tracing.py  metrics.py     # OpenTelemetry spans, Prometheus metrics      [6.3]
│   ├── api/
│   │   ├── server.py                      # FastAPI app, /v1/search, /v1/ask, SSE        [3.4, 6.1]
│   │   ├── schemas.py                     # request/response models                      [3.4]
│   │   ├── auth.py                        # API keys / JWT, user groups                  [7.1]
│   │   └── deps.py                        # dependency wiring from config                [3.4]
│   └── worker.py                          # ingestion + sync job consumer                [7.1]
│
├── eval/
│   ├── schema.py                          # EvalItem, EvidenceSpan, RunRecord            [2.1]
│   ├── metrics.py                         # recall@k, MRR, nDCG, span metrics, abstention [2.1]
│   ├── stats.py                           # bootstrap CIs, paired bootstrap, Cohen's kappa [2.1, 4.4]
│   ├── judge.py                           # LLM judge with rubric                        [4.4]
│   ├── runner.py                          # config in → outputs.jsonl + runs.jsonl row   [2.3]
│   ├── report.py                          # comparison tables vs baseline                [2.4]
│   ├── diagnose.py                        # failure stage per question                   [10.1]
│   ├── benchmarks/
│   │   ├── base.py                        # BenchmarkAdapter protocol                    [2.2]
│   │   ├── beir.py                        # SciFact, NFCorpus, FiQA                      [2.2]
│   │   ├── multihop_rag.py                # 609 articles, 2,556 queries                  [3.5]
│   │   ├── mtrag.py                       # multi-turn conversations                     [3.6]
│   │   ├── frames.py                      # 824 questions + Wikipedia articles           [9.1]
│   │   ├── crag.py                        # Comprehensive RAG Benchmark                  [9.1]
│   │   └── legalbench_rag.py              # span-level legal retrieval (mini first)      [9.1]
│   ├── splits/                            # frozen dev/test query ID lists (committed)   [2.2+]
│   ├── labels/                            # your human labels for judge validation       [4.4]
│   └── results/                           # runs.jsonl (committed), outputs (gitignored) [2.3]
│
├── tests/
│   ├── conftest.py                        # fixtures: fake embedder, fake LLM, tmp stores
│   ├── unit/                              # one file per module
│   ├── property/                          # hypothesis-based tests (chunker, RRF, ingest)
│   ├── contract/                          # shared suites for every VectorStore, KeywordIndex, Connector
│   ├── integration/                       # docker stack: pgvector, API end to end       [5.x]
│   ├── security/                          # prompt injection, ACL and permission leaks   [7.x, 11.x]
│   └── fixtures/                          # sample md/html/pdf, recorded HTTP, test website
│
├── load/                                  # load-test scripts                            [7.6]
├── migrations/                            # SQL for pgvector schema                      [5.2]
├── deploy/
│   ├── docker/api.Dockerfile              #                                             [5.3]
│   ├── compose.yaml                       # api, worker, db, redis; profile local-llm    [5.3]
│   └── config/                            # deployment YAML
├── data/                                  # downloaded datasets, indexes (gitignored)
└── docs/
    ├── design/rag_system.pdf              # the design document
    ├── IMPLEMENTATION_PLAN.md             # this file
    ├── decisions.md                       # date, decision, options, reason
    ├── results.md                         # ladder tables, experiments, conclusions
    └── eval-protocol.md                   # splits, judge rubric, statistics
```

---

## 3. Tech stack and versions

| Need | Choice |
|---|---|
| Python | 3.12, managed by `uv` |
| Lint / format / types | ruff, mypy (strict on `ragkit/` and `eval/`) |
| Tests | pytest, hypothesis (property tests), respx or vcrpy (recorded HTTP), pytest-asyncio |
| Config | pydantic v2, pydantic-settings, PyYAML |
| Embeddings | sentence-transformers; start with `BAAI/bge-small-en-v1.5` (384-dim, CPU) |
| Reranker | `cross-encoder/ms-marco-MiniLM-L-6-v2` |
| Vector store | faiss-cpu, then PostgreSQL 16 + pgvector |
| Keyword search | your own BM25 (bm25s, method lucene, only as a test oracle) |
| LLM | OpenAI-compatible client; Ollama locally; a hosted model for final runs |
| API | FastAPI, uvicorn, server-sent events |
| Datasets | `datasets` (Hugging Face), `beir` helpers optional |
| Connectors | httpx, selectolax, Playwright, cryptography (Fernet) |
| Ops | Docker, docker compose, OpenTelemetry, prometheus-client, Redis |

Pin versions in `uv.lock`. Check each library's current documentation when implementing; APIs
change.

---

## 4. Phase 0 — Setup (start of week 1)

### Step 0.1 — Repository skeleton and CI
- **Goal:** an empty but fully checked project.
- **Design:** §23 Project Structure, §22 Testing Strategy.
- **Build:** `pyproject.toml` (package `ragkit`; extras `server`, `faiss`, `pgvector`, `redis`,
  `eval`, `connectors`; `qdrant` only if that adapter is ever added), `.python-version`,
  `.gitignore` (includes `.mcp.json`),
  `.env.example`, `.pre-commit-config.yaml`, `.github/workflows/ci.yml`, `README.md` stub,
  empty package folders with `__init__.py`, `tests/unit/test_smoke.py`, `docs/decisions.md`.
  Copy `rag_system.pdf` into `docs/design/`.
- **Tests first:** `test_smoke.py` imports `ragkit` and checks `ragkit.__version__`.
- **Verify:**
  ```
  uv sync --all-extras
  uv run pytest -q          # 1 passed
  uv run ruff check .       # All checks passed
  uv run mypy ragkit        # Success
  uv run mypy eval          # Success
  ```
  Push to GitHub: the CI workflow runs green.
- **Done when:** the full check passes locally and in CI; `data/` and `.env` are ignored
  (`git check-ignore data/x .env` prints both).

### Step 0.2 — Configuration
- **Goal:** typed config loaded from YAML with environment overrides and a stable hash.
- **Design:** §7 Configuration.
- **Build:** `ragkit/config.py`, `configs/base.yaml`.
- **Tests first:**
  - loading `base.yaml` gives typed objects with defaults;
  - `RAG__LLM__MODEL=x` overrides `llm.model`;
  - an unknown key or wrong type fails at load time with a clear message;
  - `config_hash()` is identical for equal configs and different when any value changes;
    secrets are excluded from the hash.
- **Verify:** `uv run python -c "from ragkit.config import load_config; c=load_config('configs/base.yaml'); print(c.config_hash()[:12])"` prints a 12-character hash, the same on two runs.
- **Done when:** tests pass; invalid configs fail fast.

### Step 0.3 — Models, ports, registry, fakes
- **Goal:** the core types and plugin system everything else builds on.
- **Design:** §6.1–6.3 (Data Models, Ports, Registry and Plugins).
- **Build:** `ragkit/models.py` (including `Block` from §8.2), `ragkit/ports.py`,
  `ragkit/registry.py`, `ragkit/ids.py`, `ragkit/embed/fake.py`, `ragkit/generate/llm/fake.py`.
- **Tests first:**
  - `@register` twice with the same name raises; `create()` with an unknown type raises with the
    available names listed;
  - a plugin declared through an entry point in a test package is discovered by `load_plugins()`;
  - `FakeEmbedder` returns unit-norm vectors, the same vector for the same text, and similar
    vectors for texts sharing words (hash of word n-grams);
  - `FakeLLM` returns scripted responses and records the messages it received;
  - `stable_id()` is deterministic and changes when any input changes.
- **Verify:** `uv run pytest tests/unit -q` all pass; `uv run mypy ragkit` clean.
- **Done when:** `ports.py` and `models.py` contain only `Protocol`s and frozen dataclasses and
  import only the standard library, `typing` and `numpy` (vectors are `np.ndarray`).
- **Types to define in `models.py`** (frozen dataclasses): `Message(role, content)`;
  `Completion(text, input_tokens, output_tokens, model_id, finish_reason)`;
  `Citation(n, chunk_id, doc_id, title, section, start, end, supported)`;
  `Verification(sentences: list of (text, cited_ns, supported))`;
  `Answer(status "answered"|"not_found", text, citations, verification, timings_ms, usage, trace_id)`;
  `Block` exactly as in design §8.2. `Turn` and `TableSchema` are added only in their steps
  (3.6 and V.2). Read design §6 and §8.2 fully before starting this step.

---

## 5. Phase 1 — Ingestion and retrieval core (week 1)

### Step 1.1 — Loaders with sections and blocks
- **Goal:** Markdown, HTML, PDF and plain text become `Document`s with sections and blocks.
- **Design:** §8.1 Loaders, §8.2 "Blocks from the loaders".
- **Build:** `ragkit/ingest/loaders/{markdown,html,pdf,plaintext}.py`; `ragkit/cli.py` (Typer)
  with only the `debug-load` command; fixtures in `tests/fixtures/docs/` — an HR-handbook Markdown file with nested headings,
  a list, a table and a code block; an HTML page with navigation and footer; a two-page PDF.
- **Tests first:**
  - heading paths are correct (`("Leave Policy", "Sick Leave")`);
  - blocks have the right kinds and their spans slice back to the exact source text;
  - HTML navigation and footer text are not in `Document.text`;
  - tables keep their header in `Block.header`;
  - PDF chunks record page numbers in metadata;
  - whitespace and Unicode (NFC) normalisation make cosmetically different files hash the same.
- **Verify:** `uv run ragkit debug-load tests/fixtures/docs/handbook.md` prints sections and blocks
  as a tree. Check it by eye against the file.
- **Done when:** every block span slices to its text (property test over all fixtures).

### Step 1.2 — Chunkers: fixed baseline and structure-aware **[plan mode]**
- **Goal:** both chunkers from §8.2, so their difference can be measured later.
- **Design:** §8.2 Chunking (all of it), §14.3 chunking evidence.
- **Build:** `ragkit/tokenize.py`, `ragkit/ingest/chunkers/fixed.py`,
  `ragkit/ingest/chunkers/structure_aware.py` (helpers `_text.py`, `_common.py`); add the
  `debug-chunk` command to `ragkit/cli.py`; `Section.heading_start`; chunker settings in
  `config.py` (see decisions D23-D30). Unit tests use the `words` tokenizer and never download.
- **Tests first (unit):**
  - the worked example from §8.2: the "Sick Leave" section packs into chunks ending at paragraph
    ends; the 8-word "Holidays" section is merged with its neighbour;
  - a paragraph containing "…unless…" is never split when it fits;
  - an oversized table splits by rows and every part starts with the header row;
  - an oversized list splits between items and repeats the lead-in sentence;
  - `embed_text` starts with "title > heading path"; `text` does not;
  - keep-together regex units are never split.
- **Tests first (property, hypothesis):** for random documents —
  - no chunk crosses a section;
  - no chunk exceeds `max_tokens` unless it is a single keep-together unit;
  - no block that fits within `max_tokens` is split;
  - the union of chunk spans covers every character of every section (overlap allowed);
  - chunk IDs are stable across runs.
- **Verify:** `uv run ragkit debug-chunk tests/fixtures/docs/handbook.md --chunker structure-aware`
  prints each chunk with its token count and heading path. Compare with `--chunker fixed`.
- **Done when:** all tests pass, including 200+ hypothesis examples per property.

### Step 1.3 — Embedder and embedding cache
- **Goal:** batched local embeddings, cached by content.
- **Design:** §8.4 Embedding at Scale.
- **Build:** `ragkit/embed/sentence_transformers.py`, `ragkit/embed/cache.py`,
  `ragkit/embed/presets.py`, `ragkit/embed/fingerprint.py`, `ragkit/embed/factory.py`,
  `ragkit/stores/index_meta.py`; per-model and per-collection embedder config; torch from the
  PyTorch CPU index (decisions D32-D37). `openai_compat.py` is optional and not built yet.
- **Tests first:**
  - cache: second call for the same `(model_id, text)` returns the stored vector without calling
    the model (use a counting fake);
  - a different model ID is a cache miss;
  - vectors are unit length; batches are sorted by length and results returned in input order;
  - `@pytest.mark.slow`: the real model returns shape `(n, 384)` for `bge-small-en-v1.5`.
- **Verify:** `uv run pytest -m slow tests/unit/test_embed_st.py` passes (downloads the model
  once into the Hugging Face cache).
- **Done when:** the embedder is selected from config by name through the registry.

### Step 1.4 — Vector store (FAISS) and metadata store
- **Goal:** add, delete, search with filters; one shared contract test suite.
- **Design:** §10.1 Vector Store Adapters.
- **Build:** `ragkit/stores/vector/memory_store.py`, `ragkit/stores/vector/faiss_store.py`
  (`IndexIDMap` over `IndexFlatIP`), `ragkit/stores/metadata.py` (SQLite),
  `tests/contract/test_vector_store_contract.py`; also `ragkit/stores/filters.py`,
  `ragkit/stores/factory.py`. The first upsert binds the index to the embedder fingerprint
  (decisions D38-D42); files live under `data/` (git-ignored).
- **Tests first (contract, run against every store):** upsert then search returns the nearest
  vectors in the right order; delete by document removes all its chunks; filters on metadata
  (including `acl` any-of) work; re-upserting the same chunk ID replaces it; save and reload
  give identical results.
- **Verify:** `uv run pytest tests/contract -q` — the same suite passes for memory and FAISS.
- **Done when:** FAISS results equal brute-force results on 1,000 random vectors.

### Step 1.5 — BM25 keyword index (your own implementation)
- **Goal:** a correct, reasonably fast BM25 over chunks.
- **Design:** §10.3 Keyword Index Adapters; BM25 formula in the search-engine design if needed.
- **Build:** `ragkit/stores/keyword/bm25.py` (inverted index, document lengths, Lucene IDF
  `ln(1 + (N - n + 0.5)/(n + 0.5))`, k1 = 0.9, b = 0.4 as defaults for BEIR comparability —
  record the choice in `docs/decisions.md`), `tests/contract/test_keyword_contract.py`.
- **Tests first:**
  - scores match hand-computed values on a 3-document example;
  - ranking matches `bm25s` with `method="lucene"` (dev-only oracle; its scores equal ours divided by `k1 + 1`) on 200 random documents and queries
    (same tokenisation, same parameters, same IDF variant);
  - delete removes a document from postings and statistics;
  - filters behave as in the vector contract.
- **Verify:** `uv run pytest tests/unit/test_bm25.py tests/contract -q`.
- **Done when:** oracle agreement holds and the contract suite passes.

### Step 1.6 — Ingest and search from the CLI
- **Goal:** first end-to-end: files in, ranked chunks out.
- **Build:** `ragkit/ingest/pipeline.py` (non-incremental for now; calls `store.save()` after each batch), add the `ingest` and `search`
  commands to `ragkit/cli.py`, `configs/base.yaml` updated.
- **Tests first:** integration test with fixtures and `FakeEmbedder`: ingest, then a query whose
  words appear in one section returns that section's chunk first for BM25 and dense search.
- **Verify:**
  ```
  uv run ragkit ingest tests/fixtures/docs --collection demo
  uv run ragkit search "medical certificate deadline" --collection demo --mode bm25
  uv run ragkit search "medical certificate deadline" --collection demo --mode dense
  ```
  Both list the Sick Leave chunk near the top, with heading path and score.
- **Done when:** commands work on Windows and Linux.

---

## 6. Phase 2 — Evaluation and first benchmark (week 2)

### Step 2.1 — Evaluation schema, metrics and statistics
- **Goal:** trustworthy metric code before any benchmark numbers exist.
- **Design:** §13.1–13.4 Evaluation Harness.
- **Build:** `eval/schema.py`, `eval/metrics.py`, `eval/stats.py`.
- **Tests first:** every metric against hand-computed examples:
  - Recall@k, MRR, nDCG@k (graded relevance; check against the formula in §13.2);
  - span overlap: a chunk is relevant if it overlaps a gold span; graded 2/1 for full/partial;
  - abstention precision/recall;
  - bootstrap CI contains the true mean in a simulated test (≈95% of 1,000 trials);
  - paired bootstrap on identical arrays gives a difference of 0 with an interval around 0;
  - Cohen's kappa on a textbook example.
- **Verify:** `uv run pytest tests/unit/test_metrics.py tests/unit/test_stats.py -q`.
- **Done when:** nDCG agrees with `pytrec_eval` (or `ranx`) on a random run, used only as an
  oracle in tests.

### Step 2.2 — BEIR adapter and frozen splits
- **Goal:** SciFact, NFCorpus and FiQA load as documents plus evaluation items.
- **Design:** §15.2 Benchmark Adapters, §15.3 Protocol.
- **Build:** `eval/benchmarks/base.py`, `eval/benchmarks/beir.py`, `ragkit bench prepare`,
  `eval/splits/beir-scifact.json`, `eval/splits/beir-nfcorpus.json` and
  `eval/splits/beir-fiqa.json` (frozen dev/test query IDs for all three datasets).
- **Data:** BEIR datasets are on Hugging Face (`BeIR/scifact`, `BeIR/scifact-qrels`, etc.).
  Confirm the current location before writing the downloader.
- **Split rule:** BEIR gives test queries with relevance labels. Take a fixed, seeded 30% as dev
  for all tuning; the remaining 70% is test. Commit the ID lists for scifact, nfcorpus and fiqa.
  **Exception to the dev-only rule:** `--split all` is allowed only for sanity checks that
  reproduce a published number for a single retriever on the full query set with no tuning: BM25
  against the BEIR numbers, and the dense embedder against its published MTEB score (design 15.2).
  Never use `all` for comparisons or decisions.
- **Tests first:** the adapter converts a tiny fixture in BEIR format (corpus.jsonl,
  queries.jsonl, qrels.tsv) correctly; the split is deterministic and disjoint.
- **Verify:** `uv run ragkit bench prepare beir-scifact` prints document and query counts
  (SciFact: about 5,000 documents and 300 test queries) and the dev/test sizes.
- **Done when:** counts match the dataset card.

### Step 2.3 — Runner and first baselines (sanity check)
- **Goal:** reproducible runs that write results rows; reproduce a published BM25 number.
- **Design:** §13.5 Experiment Runner.
- **Build:** `eval/runner.py`, `configs/bench/b0-bm25.yaml`, `configs/bench/b1-dense.yaml`,
  `ragkit bench run`.
- **Tests first:** runner with fakes writes `outputs.jsonl` and one `runs.jsonl` row containing
  config hash, git commit, split, metrics with CIs.
- **Verify:**
  ```
  uv run ragkit bench run beir-scifact --config configs/bench/b0-bm25.yaml --split all
  ```
  (`--split all` is permitted here only; see the exception in Step 2.2.)
  nDCG@10 should be close to the BEIR paper's BM25 value for SciFact (Section 17). A gap of a few
  points is normal (tokenisation, stemming); a large gap means a bug — check tokenisation, IDF and
  that document titles are included.
- **Done when:** BM25 is within the expected range on SciFact and NFCorpus; dense (b1) runs and is
  recorded. Note both in `docs/results.md`.

### Step 2.4 — Hybrid retrieval with RRF and the first ladder
- **Goal:** B0–B2 on three BEIR datasets with confidence intervals.
- **Design:** §11.1 Hybrid Retrieval, §11.2 Reciprocal Rank Fusion.
- **Build:** `ragkit/retrieve/fusion.py`, `ragkit/retrieve/hybrid.py`, `eval/report.py`,
  `configs/bench/b2-hybrid.yaml`.
- **Tests first:** RRF on hand-made rankings (document in both lists beats one in a single list);
  property: output contains each input chunk exactly once; hybrid runs both searches concurrently
  (fake searches with delays finish in ~max, not sum).
- **Verify:** `uv run ragkit bench report beir-scifact` prints a table: B0, B1, B2 with nDCG@10,
  Recall@100 and 95% CIs on the dev split.
- **Done when:** the table is in `docs/results.md` with one line of interpretation per dataset.

---

## 7. Phase 3 — Generation and API (week 3)

### Step 3.1 — LLM client
- **Goal:** one OpenAI-compatible client for Ollama and hosted APIs.
- **Design:** §12.3 LLM Client Adapters.
- **Build:** `ragkit/generate/llm/base.py`, `ragkit/generate/llm/openai_compat.py`.
- **Tests first (recorded HTTP):** request format; retries with backoff on 429/5xx and no retry on
  400; timeout; concurrency limit; token and cost accounting from a price table in config;
  streaming yields chunks in order.
- **Verify (manual, needs Ollama):** `uv run ragkit llm-ping` returns a short completion from the
  local model and prints tokens used.
- **Done when:** no test touches the network.

### Step 3.2 — Context, prompt, citations
- **Build:** `ragkit/generate/context.py`, `ragkit/generate/prompts/answer_v1.txt`,
  `ragkit/generate/citations.py`.
- **Tests first:** chunks numbered with title and section; token budget drops lowest-ranked chunks
  first; best chunk first; citation parser extracts `[1][3]`, flags `[7]` when only 5 sources were
  given, and detects `NOT_FOUND`; prompt version is part of the config hash.
- **Done when:** the prompt text matches §12.2 and is loaded from the versioned file.

### Step 3.3 — Pipeline
- **Build:** `ragkit/pipeline.py` (`RAGPipeline.from_config`, `answer()`), tracer spans with timings.
- **Tests first:** with fakes — normal answer with citations; empty retrieval returns `not_found`
  without calling the LLM; timings recorded per stage.
- **Verify:** `uv run ragkit ask "What is the sick leave certificate deadline?" --collection demo`
  prints an answer with `[n]` citations from Ollama.
- **Done when:** the library works without the API server.

### Step 3.4 — FastAPI service
- **Build:** `ragkit/api/server.py`, `schemas.py`, `deps.py`; `/v1/search`, `/v1/ask`, `/healthz`,
  `/readyz`.
- **Tests first:** FastAPI `TestClient` with fakes: response shape from §17.1; 422 on invalid
  input; readiness false until stores are loaded.
- **Verify:** `uv run uvicorn ragkit.api.server:app` then `curl -X POST localhost:8000/v1/ask -H "Content-Type: application/json" -d "{\"question\":\"...\",\"collection\":\"demo\"}"`.
- **Done when:** OpenAPI docs at `/docs` show both endpoints.

### Step 3.5 — MultiHop-RAG adapter (first end-to-end benchmark)
- **Goal:** end-to-end answers with gold evidence and null queries.
- **Data:** Hugging Face `yixuantt/MultiHopRAG` (corpus of 609 news articles; 2,556 queries).
  Confirm the file layout before writing the adapter.
- **Build:** `eval/benchmarks/multihop_rag.py`, its scorer (retrieval Hits@k/MRR against gold
  evidence; answer accuracy per query type; null queries count as correct only if the system
  abstains), frozen dev/test split stratified by query type.
- **Verify:** `uv run ragkit bench run multihop-rag --config configs/bench/b2-hybrid.yaml --split dev --limit 50`
  produces per-type accuracy and retrieval numbers. Read 10 outputs by hand.
- **Done when:** results recorded with token cost; you understand which query types fail.

### Step 3.6 — Multi-turn sessions and MTRAG
- **Goal:** follow-up questions work inside a session and are measured separately.
- **Design:** §11.7 Multi-Turn Conversations; §17.1 (session_id, DELETE /v1/sessions/{id}).
- **Build:** `ragkit/conversation/sessions.py` (SQLite first, Redis in Phase 6),
  `ragkit/conversation/condense.py`, prompt `condense_v1.txt`, pipeline and API changes,
  `eval/benchmarks/mtrag.py`.
- **Data:** MTRAG (IBM; 110 conversations, average 7.7 turns, 842 tasks, four corpora). Confirm
  the release location from the paper's repository before writing the adapter.
- **Tests first:**
  - a session of three turns with `FakeLLM`: the condenser receives the history and its output is
    what retrieval receives;
  - a standalone first question skips the condenser (no LLM call);
  - another user's session ID is rejected; expired sessions return empty history;
  - the answer cites only chunks retrieved in the current turn;
  - `DELETE /v1/sessions/{id}` removes the history.
- **Verify:**
  ```
  uv run ragkit chat --collection demo     # ask, then a follow-up such as "what about interns?"
  uv run ragkit bench run mtrag --config configs/bench/b3-rerank.yaml --split dev --limit 30
  ```
  The chat trace shows the rewritten question. The MTRAG report shows Recall@5 and answer quality
  for first turns and later turns separately, with rewriting off and on.
- **Done when:** the later-turn gap with and without rewriting is recorded in `docs/results.md`.

---

## 8. Phase 4 — Answer quality (week 4)

### Step 4.1 — Cross-encoder reranker (B3)
- **Build:** `ragkit/retrieve/rerank.py`, `configs/bench/b3-rerank.yaml`.
- **Tests first:** batches; preserves chunk identity; top-n respected; fake scorer ordering.
- **Verify:** ladder B0–B3 on SciFact, NFCorpus, FiQA and MultiHop-RAG dev. Reranking should help
  nDCG@10 on most BEIR sets (Section 17); record latency per query.
- **Done when:** B3 row in `docs/results.md` with latency.

### Step 4.2 — Abstention threshold
- **Build:** threshold in the pipeline; `ragkit eval calibrate-abstention`.
- **Verify:** sweep thresholds on MultiHop-RAG dev; plot abstention precision vs recall on null
  queries and false abstention on answerable ones; choose and record the operating point.
- **Done when:** the chosen threshold and the plot are in `docs/results.md`.

### Step 4.3 — Citation verification
- **Build:** `ragkit/generate/verify.py` (LLM check first; NLI model optional).
- **Tests first:** supported sentence passes; unsupported sentence flagged; policy modes
  (flag / remove / regenerate once).
- **Verify:** faithfulness before vs after on 50 MultiHop-RAG dev questions.

### Step 4.4 — LLM judge and its validation
- **Build:** `eval/judge.py` with the rubric in §13.3; `eval/labels/` format;
  `ragkit eval label` (a simple CLI that shows question, gold answer, system answer and records
  your 0/1/2 score).
- **Your task:** label 100 answers yourself.
- **Verify:** `ragkit eval judge-agreement` reports Cohen's kappa between you and the judge.
- **Done when:** kappa is reported; if it is low, fix the rubric before trusting judged metrics.

---

## 9. Phase 5 — Persistence and deployment (week 5)

### Step 5.1 — Incremental ingestion with manifest
- **Tests first (property):** ingesting twice equals ingesting once; changing one document
  re-embeds only its chunks (counting embedder); deleted source documents disappear.
### Step 5.2 — pgvector store
- **Build:** `migrations/001_chunks.sql`, `ragkit/stores/vector/pgvector_store.py`.
- **Verify:** the vector contract suite passes against PostgreSQL in Docker
  (`pytest -m integration`), and SciFact B2 results match FAISS within noise.
### Step 5.3 — Docker and compose
- **Build:** `deploy/docker/api.Dockerfile`, `deploy/compose.yaml` (api, worker, db, redis;
  profile `local-llm` for Ollama), health and readiness checks.
- **Verify:** `docker compose -f deploy/compose.yaml up -d` then `/readyz` returns 200 and
  `/v1/ask` answers.
- **Done when:** a fresh clone runs with the README's three commands.

---

## 10. Phase 6 — Streaming, caching, observability, CI gate (week 6)

- **6.1 Streaming:** SSE events `token`, `citations`, `verification`, `done`; test with
  `TestClient` stream.
- **6.2 Caches:** embedding cache (done), retrieval cache keyed by question + filters + groups +
  config hash + index version; test that a new index version misses.
- **6.3 Tracing and metrics:** spans per stage; Prometheus metrics from §20; cost per query.
- **6.4 CI evaluation gate:** `eval-gate.yml` runs BM25 + dense retrieval on SciFact dev with
  cached embeddings and fails if nDCG@10 drops more than a set margin vs `main`.
- **Done when:** p50/p95 per stage and cost per query appear in `docs/results.md`.

---

## 11. Phase 7 — Connectors I (week 7)

- **7.1 Workers, jobs, collections, ACL:** job queue, `/v1/jobs`, auth with groups, ACL filter
  inside store queries. **Security test:** a user without access never receives a restricted
  chunk (`tests/security/test_acl_leak.py`).
- **7.2 Connector interface and contract suite** (§9.3, §9.12), with recorded HTTP responses.
- **7.3 Web crawler:** allow-list, sitemap, robots.txt, per-host rate limit, main-content
  extraction, SSRF protection (block private IPs). Test against a local static test website in
  `tests/fixtures/site/`.
- **7.4 Git and OpenAPI connectors.**
- **7.5 Scheduler:** one sync job per source, lock, cursor saved only after commit; crash test
  (kill mid-sync, rerun, no missing items).
- **7.6 Load test:** concurrent `/v1/ask` with `FakeLLM` to measure system overhead.
- **Verify:** a public documentation website and a Git repository sync incrementally into one
  collection; second sync fetches only changes.

---

## 12. Phase 8 — Connectors II and freshness (week 8)

- **8.1 Credential store:** Fernet envelope encryption, key from environment; secrets never in
  logs (test with a log capture).
- **8.2 One OAuth connector** (Google Drive or Confluence — decide and record in
  `docs/decisions.md`): authorization-code flow, refresh, permission inheritance.
- **8.3 Webhooks:** immediate re-sync of changed items.
- **8.4 Freshness check** (§9.9): version check on cited chunks before answering; live re-fetch
  on change; "as of" label on timeout. **Staleness test:** edit a synced page, ask, measure the
  stale-answer rate with the check off and on.
- **8.5 Browser connector:** saved Playwright session, re-auth on expiry.
- **8.6 Live mode:** per-source live search, timeout, merge through RRF and reranker.
- **Done when:** leak tests and staleness tests pass and their numbers are recorded.

---

## 13. Phase 9 — Full benchmark suite and baseline ladder (week 9)

### Step 9.1 — Remaining adapters
| Benchmark | Source (confirm before coding) | Notes |
|---|---|---|
| FRAMES | Hugging Face `google/frames-benchmark` | Questions plus Wikipedia links; adapter fetches and caches the linked articles as the corpus |
| CRAG | `facebookresearch/CRAG` GitHub (mirrors exist on Hugging Face) | Large; start with a stratified subsample; implement its scoring (correct / missing / hallucinated) |
| LegalBench-RAG | ZeroEntropy's release (see the paper's repository link); use the *mini* version first | Span-level ground truth; reuse span metrics from Step 2.1 |
| (optional) LIT-RAGBench, ViDoRe, Hindi-BEIR, MIRACL | As in §15.1 | Only when the matching feature exists |

### Step 9.2 — Cross-reference expansion and keep-together rules
- **Design:** §11.3 Following Cross-References.
- **Build:** `ragkit/retrieve/xref.py` (label map, reference detection, resolution, term index,
  expansion with budget and cycle check).
- **Tests first:** the "contract staff" example from §11.3; cycles stop; unresolved references
  reported; ACL applied to referenced chunks.

### Step 9.3 — Structure-aware vs fixed chunking (B4)
- **Metrics (D60):** document-level metrics, span recall at an equal token budget (build that
  metric in this step) and answer quality; chunk-level recall is not comparable across chunkers.
- Run B3 with fixed chunks vs B4 with structure-aware chunks on MultiHop-RAG, LegalBench-RAG and
  BEIR. Keep structure-aware only if it wins (§14.3).

### Step 9.4 — Full ladder B0–B5
- **Verify:** `ragkit bench report --all` prints the ladder for every core benchmark with 95% CIs,
  per category, plus tokens and latency.
- **Done when:** the ladder table is in `docs/results.md` with a short interpretation.

---

## 14. Phases 10–11 — Diagnose and improve (weeks 10–11)

### Step 10.1 — Failure diagnosis
- **Build:** `eval/diagnose.py`: for each wrong dev answer, decide the failing stage
  (not retrieved / ranked low / misused / unsupported / leaked) per §4.5, and count by stage and
  question type.
- **Verify:** `ragkit eval diagnose --run <id>` prints the breakdown.

### Steps 10.2 and 11.1 — Two improvement cycles
For each cycle:
1. Pick the biggest failure bucket; choose a method from the table in §16.2.
2. Write the hypothesis in `docs/results.md`.
3. Implement behind a config flag (e.g. `retrieval.query_transform: decompose`).
4. Run dev; paired bootstrap vs previous best; keep only if the CI excludes zero on the target
   category and nothing else gets significantly worse.
5. Confirm once on test.

Likely candidates: query decomposition with iterative retrieval (multi-hop), contextual chunk
enrichment (single-hop recall), abstention recalibration or a corrective evaluator (null queries).

### Step 10.3 — ANN index study
- Flat vs IVF vs HNSW: recall@10 vs exact, latency, memory; plot the recall–latency curve.

### Step 11.2 — Chunk-size sweep and prompt-injection set
- Sweep `max_tokens` (200 / 400 / 800); add adversarial documents and measure attack success rate.

---

## 15. Phase 12 — Final runs and write-up (week 12)

- **12.1** Final test-split runs on all core benchmarks with the final config; one run each.
- **12.2** README: summary, demo GIF, architecture diagram, quick start, results table with
  hardware and config hash, design decisions, limitations.
- **12.3** Fill the resume bullets in §28 of the design with real numbers.
- **Done when:** a new user can reproduce one benchmark row from the README alone.

---

## 16. After v1 — more formats and table questions

### Step V.1 — More document formats
Follow §25.1–25.2 of the design: plain text and code, Word, PowerPoint, then CSV/Excel and PDF
tables, then OCR, email, audio. Each new loader needs fixtures, loader tests, 20+ tagged evaluation
questions and per-format metrics before it is listed as supported (§25.4).

### Step V.2 — Bounded SQL route for table questions **[plan mode]**
- **Goal:** aggregation questions over CSV/Excel sources are answered from read-only SQL results.
- **Design:** §25.3 Table Questions: A Bounded SQL Route.
- **Build:** `ragkit/tables/{loader,router,sql_tool,grounding}.py`, prompts `route_v1.txt` and
  `sql_v1.txt`, pipeline branch for `table` and `both`.
- **Tests first:**
  - validator rejects `INSERT`, `UPDATE`, `DELETE`, `DROP`, `ATTACH`, `PRAGMA`, multiple statements,
    comments hiding a second statement, and tables outside the allow-list;
  - validator adds a `LIMIT` when missing; execution times out on a deliberately slow query;
  - the connection is read-only (a write attempted directly through it fails);
  - grounding check rejects an answer containing a number absent from the result rows;
  - failed generation falls back to the text pipeline and the response says so;
  - ACL: a user without access to a table gets no SQL run against it.
- **Verify:** 30–50 hand-written aggregation questions over public CSV datasets with reference
  SQL: report routing accuracy, execution accuracy and rejected-query rate.
- **Done when:** results recorded; zero validator bypasses in the security tests.

---

## 17. Reference numbers for sanity checks

Use these only to catch bugs, not as targets. Confirm against the papers before relying on them.

| Check | Expected | If far off |
|---|---|---|
| BM25 nDCG@10, BEIR SciFact | about 0.66 (BEIR paper, Table 2) | tokenisation, missing titles, wrong IDF |
| BM25 nDCG@10, BEIR NFCorpus | about 0.33 | same |
| BM25 nDCG@10, BEIR FiQA | about 0.24 | same |
| Reranking (BM25 + cross-encoder) vs BM25 | better on most BEIR datasets (16 of 18 in the paper) | reranker input truncation, wrong score order |
| MultiHop-RAG retrieval | best setup in the paper: Hits@10 ≈ 0.75 with a commercial embedder + reranker | gold-evidence mapping in the adapter |
| MultiHop-RAG answers | GPT-4 accuracy 0.56 with retrieval, 0.89 with gold evidence | null-query scoring |
| FRAMES | naive no-retrieval 0.41; multi-step pipeline 0.66 (Gemini 1.5 Pro) | judge prompt, article fetching |
| CRAG | straightforward RAG ≈ 44% accuracy in the paper | scoring of missing vs hallucinated |
| MTRAG | Recall@5 about 0.89 on first turns vs 0.47 on later turns (paper) | condenser not applied, history not passed |
| BIRD (text-to-SQL, reference only) | best model ≈ 40% execution accuracy vs ≈ 93% for humans (paper) | expect SQL errors; keep validator strict |

Your numbers will differ because models differ; what matters is that BM25 matches and that the
ladder moves in sensible directions.

---

## 18. Core modules you must be able to explain

Interviewers will ask about these. After the step that creates each one, read it until you can
explain every line and answer the question next to it.

| Module | Be ready to answer |
|---|---|
| `chunkers/structure_aware.py` | Why pack whole blocks? What happens to an oversized table? Did it beat fixed chunking? |
| `stores/keyword/bm25.py` | What do k1 and b do? Why this IDF form? |
| `retrieve/fusion.py` | Why RRF instead of adding scores? What does k = 60 do? |
| `retrieve/rerank.py` | Bi-encoder vs cross-encoder; why rerank only 30–50? |
| `retrieve/xref.py` | How are references resolved; how are cycles and budgets handled? |
| `eval/metrics.py` | Recall@k vs nDCG; span-level relevance |
| `eval/stats.py` | What a bootstrap CI means; why paired; what kappa measures |
| `pipeline.py` | Where abstention happens and why before the LLM call |
| `connectors/freshness.py` | How stale answers are prevented; what it costs |
| `conversation/condense.py` | Why rewrite follow-ups; why the previous answer is never a source |
| `tables/sql_tool.py` | How generated SQL is made safe; why validation is in code, not the prompt |
| `api/auth.py` + ACL filter | Why filter inside the store query, not after retrieval |
