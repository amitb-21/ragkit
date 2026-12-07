# Decision log

Format: date, decision, reason. Newest at the bottom. Where the implementation plan and the design
document differ, the implementation plan wins.

## 2026-12-03

### D1. `ports.py` and `models.py` may import numpy
- **Decision:** `ragkit/models.py` imports only the standard library, `typing` and `numpy`.
  `ragkit/ports.py` imports the same plus `ragkit.models` (and nothing else from ragkit), see D16.
  No other third-party imports in either file.
- **Reason:** the design's `Embedder` and `VectorStore` ports use `np.ndarray`; a numpy-free port
  layer would need a custom vector type for no benefit.

### D2. Extra types in `models.py`
- **Decision:** define `Message`, `Completion`, `Citation`, `Verification`, `Answer` and `Block`
  (as in design §8.2) as frozen dataclasses in `ragkit/models.py` at Step 0.3. `Turn` and
  `TableSchema` are added in Steps 3.6 and V.2.
- **Reason:** the design uses these types in port signatures without defining them.

### D3. Naming: the plan wins over the design
- **Decision:** keyword index at `ragkit/stores/keyword/bm25.py`, registry name `bm25`;
  frozen query-ID splits in `eval/splits/`; the decision log is `docs/decisions.md`; the design
  lives in `docs/design/`.
- **Reason:** the design's `bm25_memory.py` and `eval/dataset/` describe a hand-written question
  set that this project does not use.

### D4. Packaging extras
- **Decision:** extras are `server`, `faiss`, `pgvector`, `redis`, `eval`, `connectors`; `qdrant`
  is added only if that adapter is built.
- **Reason:** keeps installs light and matches the adapters actually planned.

### D5. CLI introduced incrementally with Typer
- **Decision:** `ragkit/cli.py` is created in Step 1.1 with `debug-load` only; Step 1.2 adds
  `debug-chunk`; Step 1.6 adds `ingest` and `search`.
- **Reason:** each step's Verify command needs its CLI command, but no earlier.

### D6. Git and secrets hygiene
- **Decision:** `main` is the branch, `origin` is the GitHub remote; `.mcp.json` is gitignored;
  one commit per step, pushed at the end of Step 0.1 so CI runs.
- **Reason:** `.mcp.json` can hold local tool credentials.

### D7. Frozen splits for all three BEIR datasets
- **Decision:** Step 2.2 commits seeded 30% dev / 70% test splits for scifact, nfcorpus and fiqa.
- **Reason:** Step 2.4's ladder runs on all three datasets and needs frozen dev sets.

### D8. `--split all` exception
- **Decision:** `--split all` is allowed only for the Step 2.3 sanity check (reproducing a
  published BM25 number on the full query set, no tuning). It is never used for comparisons or
  decisions.
- **Reason:** the published BEIR numbers are on the full query set; everything else must stay on
  dev to protect the test split.

## 2026-12-03 (Step 0.2)

### D9. Secrets are environment-only fields, not `*_env` names
- **Decision:** `llm.api_key`, `embedder.api_key`, `vector_store.dsn` and `cache.url` are
  `SecretStr` fields loaded only from `RAG__SECTION__KEY` variables. A YAML file that sets one is
  rejected. They are excluded from dumps, `repr` and `config_hash()`.
- **Reason:** the design's `api_key_env: LLM_API_KEY` and a DSN with a password in YAML conflict
  with the rule "no secrets in YAML, code, logs or Git", and `.env.example` already lists
  `RAG__*` names.

### D10. Config sections are closed models
- **Decision:** every section forbids unknown keys; `type` fields are free strings (the registry
  validates them at `create()` time). Plugin-specific parameters will need explicit fields when a
  plugin needs them.
- **Reason:** a misspelled key must fail at load time (Step 0.2 test); validating `type` here
  would block third-party plugins.

### D11. Defaults for local development
- **Decision:** defaults are `faiss`, `bm25`, `memory` cache, verifier `none`, Ollama at
  `http://localhost:11434/v1`, `index_version: v1`. The design's `pgvector`, `redis`, `llm-judge`
  verifier and `http://ollama:11434/v1` belong in deployment configs (Step 5.3).
- **Reason:** a fresh checkout must run with no Docker, and the verifier must not call an LLM
  unless asked. `eval.dataset` became `eval.splits_dir` per D3.

### D12. `reranker` is a top-level config key
- **Decision:** `reranker` sits next to `retrieval`, not inside it, as in design §7. This
  corrects the nesting guessed in D11.
- **Reason:** the PDF extraction lost the indentation; the design's layout is the reference.
  The config hash changed as a result (expected).

## 2026-12-03 (Step 0.3)

### D13. `Section.blocks`
- **Decision:** `Section` gets a `blocks: Sequence[Block] = ()` field; `Block` is exactly as in
  design 8.2.
- **Reason:** design 8.2 says loaders record blocks inside each section and its chunker pseudocode
  reads `section.blocks`, but the 6.1 `Section` has no such field.

### D14. `Judge` port deferred to Step 4.4
- **Decision:** `ports.py` has every design port except `Judge`.
- **Reason:** `Judge` needs `EvalItem` and `Grades`, which belong to `eval/` (Step 2.1). `ports.py`
  may not depend on `eval/`, and a placeholder type would be a guess.

### D15. ID and hash functions
- **Decision:** `stable_id(*parts)` is the first 32 hex characters of the SHA-256 of the parts
  encoded as a JSON list (so part boundaries and str-versus-int are unambiguous).
  `content_hash(text, metadata)` is the full SHA-256 of text plus metadata. Text normalisation
  (NFC, whitespace) is done by the loaders in Step 1.1 before hashing.
- **Reason:** IDs must be identical across runs and machines; Python's `hash()` is salted.

### D16. Fakes register themselves; ports are `runtime_checkable`
- **Decision:** `FakeEmbedder` registers as `embedder/fake`, `FakeLLM` as `llm/fake`. All ports are
  `@runtime_checkable`. `ports.py` may import `ragkit.models` (and nothing else from ragkit).
- **Reason:** lets config-driven tests build fakes through the registry, and lets tests assert
  that an adapter satisfies its port.

## 2026-12-03 (Step 1.1)

### D17. Section and title rules for loaders
- **Decision:** a heading starts a new section; `heading_path` is the chain of enclosing
  headings. A section's span runs from its first block to its last block, and sections with no
  blocks are dropped. Heading lines stay in `Document.text` but outside every section span. The
  document title is the front-matter `title`, else a leading level-1 heading (which is then not
  part of any heading path), else empty; for HTML it is `<title>` (the first h1 is left out of
  paths only when it equals the title or there is no `<title>`).
- **Reason:** gives the chunker (Step 1.2) exact spans with no stray text, and matches the plan's
  example path `("Leave Policy", "Sick Leave")` with `HR Handbook` as the title.

### D18. Document IDs and hashes
- **Decision:** `doc_id` is the path as given, with forward slashes. `content_hash` covers the
  normalised text, the title and `metadata["acl"]` only; the path and other metadata do not
  affect it.
- **Reason:** the same content must hash the same in any checkout, but an ACL change must
  trigger re-ingestion.

### D19. Normalisation
- **Decision:** `normalize_text` does NFC, LF line endings, unusual spaces to plain spaces, BOM
  removal, trailing-space removal and one-blank-line collapsing. The Markdown loader uses only
  the character-level `normalize_chars` and then tidies lines outside code fences (space runs,
  blank runs, table separator rows written as `| --- |`), so code blocks stay exactly as written.
  HTML text is whitespace-collapsed as a browser would show it.
- **Reason:** cosmetic edits must not change the hash (design 8.1), but "keep code blocks
  intact" (design 8.1) rules out collapsing blank lines inside code. The property test found
  that a blanket collapse altered code.

### D20. PDF structure and page numbers
- **Decision:** a PDF is one section of paragraph blocks (no heading or table detection).
  Paragraph ends come from blank lines in pypdf layout-mode text; wrapped lines are joined with
  a space. Page spans are stored in `metadata["pages"]` as `{page, start, end}` with
  `page_numbers(metadata, start, end)` in `ragkit/ingest/pages.py`. The chunkers (Step 1.2) copy
  the pages into each chunk's metadata.
- **Reason:** the plan says chunks record page numbers, but only the loader knows the layout;
  tables and headings need the layout-aware parser from design section 25. A paragraph that
  continues on the next page becomes two blocks.

### D21. Dependencies and CLI entry
- **Decision:** `pypdf`, `selectolax` (lexbor backend; the Modest backend is deprecated) and
  `typer` are core dependencies. `ragkit` is a console script for `ragkit.cli:app`, which has a
  group callback so `ragkit debug-load PATH` works even with a single command.
- **Reason:** the loaders and CLI are part of the library, not an optional extra.

### D22. Paragraphs split across PDF pages are merged
- **Decision:** the first paragraph of a page joins the last paragraph of the previous page when
  the previous one ends without sentence-ending punctuation (`. ! ? ...`, closing quotes and
  brackets ignored) and the new one starts with a lowercase letter. The merged block's span runs
  from the old start to the new end, so the page break (blank line) stays inside it, and
  `page_numbers()` returns both pages for it. Pages with no text are never bridged.
- **Reason:** the chunkers must not cut a paragraph in two just because a page ended (design 8.2,
  rule 2). A capital letter or a finished sentence is treated as a new paragraph.

## 2026-12-03 (Step 1.2)

### D23. Token counting
- **Decision:** a `Tokenizer` port (`name`, `offsets`, `count`). `words` counts whitespace-separated
  words (offline; unit tests and `--tokenizer words`). Any other name is a HuggingFace id or a local
  `tokenizer.json`, loaded with the `tokenizers` library (the first use of an id downloads about
  700 KB). Counts exclude `[CLS]`/`[SEP]` and truncation is switched off, so a chunk's real
  length is measured. `base.yaml` defaults to `BAAI/bge-small-en-v1.5`. The tokenizer name is
  part of every chunk id.
- **Reason:** chunk sizes must be measured the way the embedder will see them; unit tests must not
  download anything, so the HuggingFace adapter is tested with a tiny committed tokenizer file
  and only one `@slow` test uses the real model.

### D24. What the size limits bound
- **Decision:** `max_tokens` bounds the chunk text only, not the `title > heading` header. The
  chunker raises an error if the header alone exceeds a quarter of `max_tokens`. At config load,
  `chunker.max_tokens + 64` must not exceed `embedder.max_seq_length` (512 for bge-small; stored
  next to the model in the config), and `keep_together_max_tokens` defaults to
  `max_seq_length - 64` and may not exceed it.
- **Reason:** bge silently truncates longer input, so an oversized chunk would be embedded from
  its start only. 64 tokens is the allowance for the header.

### D25. Overlap rule
- **Decision:** applies only between consecutive chunks of one section (or one merged group).
  The source is the previous chunk's last block, and only if it is a plain paragraph (lists,
  tables, code, split blocks and keep-together units give none). The overlap is the whole
  paragraph if it has at most `overlap_tokens` (default 60) tokens; otherwise its last two
  sentences if they fit that budget; otherwise its last sentence if that fits; otherwise
  nothing. It is dropped if it would push the new chunk over `max_tokens`, and it counts toward
  `max_tokens`. `overlap: none` disables it. A paragraph split for being oversize repeats one
  sentence between parts, under the same cap. Each chunk records `metadata["overlap_tokens"]`.
- **Reason:** design 8.2 says "last paragraph if short, else last two sentences"; the cap makes
  "never more than `overlap_tokens`" true in every case.

### D26. Small sections and merged chunks
- **Decision:** a section under `min_tokens` merges into the previous section if that one is an
  adjacent sibling (same parent heading), else into the next adjacent sibling, repeating until
  large enough. Never across a deeper nested section; the preface and top-level intros without
  a same-parent neighbour stay small chunks. A merged chunk's `heading_path` is the shared parent
  and its text keeps each sub-section's heading line (`Section.heading_start`, a new field), as
  long as that line fits within `max_tokens`. Note the effect: on the handbook fixture the
  25-token Bereavement and 5-token Holidays sections both merge into Sick Leave, because the
  previous sibling is preferred even when it is already large.
- **Reason:** design 8.2 (no tiny chunks, citations stay precise). To revisit if measurements show
  merged chunks hurt retrieval.

### D27. Splitting oversize blocks
- **Decision:** paragraph: sentence packing, then a token-boundary cut for a single sentence that
  is still too long (`hard_split`). List: between top-level items, lead-in repeated on later
  parts; the part budget reserves room for the lead-in so it can share a chunk with part one.
  Table: by rows, header and separator repeated on later parts. Code: at blank lines, then
  between lines, then a token-boundary cut. A part with a repeated prefix is flagged
  `repeated_prefix` and is the only chunk whose text is not an exact slice of the document.
- **Reason:** design 8.2; only keep-together units may exceed `max_tokens`.

### D28. Keep-together units
- **Decision:** `chunker.keep_together` is a list of regexes (validated at config load). A block
  whose text starts with a match begins a unit that runs through the following blocks of the same
  section until the next matching block. A unit up to `max_tokens` packs like a block; one up to
  `keep_together_max_tokens` is its own chunk flagged `oversize_unit`; a larger one splits only at
  block boundaries, flagged `oversize_unit_split` (a single block that is itself too big is split
  by the rules in D27).
- **Reason:** a legal clause or definition must not be cut in two, but an unbounded unit would
  swallow the rest of its section and exceed the embedder's limit.

### D29. Chunk metadata, ids and the fixed baseline
- **Decision:** chunks copy the document metadata except the page list, add `pages` (from
  `page_numbers`) when the document has pages, and `tokens`, `overlap_tokens` and flags.
  `chunk_id = stable_id(doc_id, chunker settings and tokenizer, start, end)`. `embed_text` is
  `header + blank line + text`. The fixed chunker windows the whole text (`max_tokens`, overlap
  `overlap_tokens`), cuts at whitespace so words stay whole (the overlap can therefore exceed the
  setting by a few tokens), and embeds `title + text` with no heading path. Both chunkers accept
  the same config fields and ignore those that do not apply. The coverage property is stated for
  non-whitespace characters, because the blank lines between blocks are in no chunk.
- **Reason:** one config shape for both chunkers; the baseline keeps the title (design 14.3: a
  cheap win, and BEIR needs it) so that only structure differs in the comparison.

### D30. Known limitation: sentence splitting
- **Decision:** sentences split at `. ! ?` (plus closing quotes or brackets) followed by
  whitespace and a capital letter or digit. There is no abbreviation handling: "e.g. Section 3"
  splits after "e.g.".
- **Reason:** simple and predictable. Revisit if benchmark failures point to it.

### D31. Small sections merge with small siblings only (default); old rule kept as "any"
- **Decision:** `chunker.merge_small` is `siblings` (default) or `any`. In `siblings` mode a
  section under `min_tokens` merges only with adjacent sibling sections (same parent) that are
  also under `min_tokens`, combining until `min_tokens` is reached; a small section with no small
  sibling stays its own chunk, and a large neighbour is never absorbed. `any` is the rule from
  D26 (merge into the previous same-parent sibling even when it is large, else the next one),
  kept for a later comparison. The mode is part of chunk ids.
- **Reason:** on the handbook fixture `any` glued three unrelated subsections (Sick Leave,
  Bereavement, Holidays) into one chunk because Bereavement merged into a large Sick Leave.
  Now Bereavement and Holidays merge with each other and Sick Leave stays separate.

## 2026-12-03 (Step 1.3)

### D32. torch comes from the PyTorch CPU index on every platform
- **Decision:** `pyproject.toml` takes `torch` from an explicit `pytorch-cpu` index
  (`https://download.pytorch.org/whl/cpu`) through `tool.uv.sources`, with no platform marker.
  `torch` and `sentence-transformers` are core dependencies. The lockfile resolves to
  `torch 2.15.0+cpu` and contains no CUDA packages (`nvidia-*`, `triton`).
- **Reason:** neither CI nor a fresh clone may download multi-gigabyte GPU builds.

### D33. Per-model embedder settings, presets, and checks
- **Decision:** `embedder` has `model`, `dim`, `max_seq_length`, `query_prefix`, `document_prefix`,
  `normalize` (default true), `trust_remote_code` (default false) and `revision`. A `preset`
  (bge-small/base-en-v1.5, e5-small/base-v2, nomic-embed-text-v1.5) fills the per-model settings
  and any field next to it overrides them; a known model name alone gets its own settings; an
  unknown model must state `dim` and starts with no prefixes. `dim` and `max_seq_length` are
  checked at config load against the known models (values verified against each model's published
  files by a `network` test) and again at embedder load against the loaded model. The fake
  embedder skips the model checks.
- **Reason:** models differ in ways that silently hurt quality (prefixes, truncation, dimension).

### D34. Remote code needs an explicit opt-in and a pinned commit
- **Decision:** the nomic preset does not turn `trust_remote_code` on. Loading it fails with a clear
  message until `trust_remote_code: true` is set, and whenever it is on, `revision` must be a full
  40-character commit hash; a warning is logged at load. Both rules are enforced at config load
  and in the embedder constructor.
- **Reason:** remote code runs arbitrary code from a model repository; pinning the commit makes it
  reviewable and stops it changing under us.

### D35. Embedding cache key and the embedder fingerprint
- **Decision:** the cache key is `sha256` of model ID, dimension, role (query or document), that
  role's prefix, `normalize` and the text, so a changed prefix or role never reuses a vector.
  `EmbedderFingerprint` (model ID, dim, both prefixes, normalize) is a new model type and a new
  `Embedder.fingerprint` property. Batches are sorted by character length (shortest first) and the
  rows are returned in input order. Inference runs in a worker thread.
- **Reason:** design 8.4 keys on `model_id + text`, but vectors also depend on these other settings.

### D36. Per-collection embedder and the index metadata store
- **Decision:** `collections.<name>.embedder` replaces the global embedder wholesale (it is not
  merged field by field); other collections use the global one. Chunk limits and the keep-together
  default are checked against each collection's embedder. `IndexMetaStore` (SQLite) records each
  index's fingerprint: `bind` before adding (records on first use, refuses a different embedder),
  `check` before querying; the error says to re-index. Index names are `collection@index_version`.
  Wiring `bind` and `check` into the stores and the pipeline comes in steps 1.4 and 1.6.
- **Reason:** vectors from different embedders are not comparable; without this check a mismatch
  returns poor results with no error. The vector stores do not exist yet.

### D37. Not built in this step
- **Decision:** the optional `openai_compat.py` embedder is not built; `embedder.type` accepts
  `sentence-transformers` and `fake`.
- **Reason:** optional in the plan; no step needs it yet.

## 2026-12-03 (Step 1.4)

### D38. The first upsert binds the embedder (VectorStore port change)
- **Decision:** `VectorStore.upsert(index, chunks, vectors, *, embedder)` takes the embedder's
  fingerprint as a required keyword. The first upsert into an index binds it (through
  `IndexMetaStore`); a later upsert with a different fingerprint raises `EmbedderMismatchError`
  ("re-index") and adds nothing. Vectors must have `embedder.dim` columns. The port also gets
  `save()` (persist pending changes; a no-op for databases). The query-side check stays in
  step 1.6, where the pipeline has the embedder.
- **Reason:** the check belongs on the add path of every store, not in each caller. This differs
  from design 6.2, which still shows `upsert(index, chunks, vectors)` and no `save()`.

### D39. Filter semantics
- **Decision:** `Filter.equals` needs the key present and equal; `Filter.any_of` needs the key present
  and, for a list value, any element among the options (a scalar must be one of them). A missing
  key, an empty list or an empty options list never matches, so an ACL filter is closed by
  default. `equals` and `any_of` combine with AND. One function (`stores/filters.py`) decides this
  for every store.
- **Reason:** a chunk with no ACL must never be returned to a user who filters on groups.

### D40. FAISS store: layout, exact filtering, recovery
- **Decision:** one `IndexIDMap` over `IndexFlatIP` per index, in `<index>.faiss` (index names are
  percent-encoded) under `vector_store.path` (default `data/indexes`, git-ignored), next to
  `metadata.sqlite` (chunk text and metadata, joined by integer IDs that are never reused) and
  `index-meta.sqlite`. Filters run inside the FAISS search through an ID selector, so a selective
  filter still returns `k` results; this replaces the over-fetch-and-post-filter described in
  design 10.1. A replaced chunk gets a new ID (old vector removed, new one added). `save()` writes
  the FAISS files atomically; SQLite commits at once. On opening, whichever side lacks its partner
  is dropped (rows without vectors, vectors without rows), so a crash never leaves the store
  inconsistent; changes after the last `save()` may be lost and ingestion is rerun to repair.
- **Reason:** exact results (the Done-when check against brute force) and safe recovery.

### D41. Memory store, validation and defaults
- **Decision:** `MemoryVectorStore` is the numpy brute-force reference; given a `directory` it
  persists like FAISS (`vectors.npz` plus the same SQLite files), otherwise it is in-memory only,
  and the config's `path` never reaches it. Both stores reject: vectors that are not 2-D, a row
  count different from the chunk count, the wrong dimension, NaN or infinity, a repeated
  `chunk_id` in one call, `k <= 0` and a query that is not a vector of the index's dimension. An
  empty upsert does nothing and binds nothing; searching an unknown index returns `[]`.
- **Reason:** one contract suite (49 tests, run for both stores) defines what a store must do.

### D42. Config and factory
- **Decision:** `vector_store` gains `path` (default `data/indexes`). `EmbedderConfig.fingerprint`
  gives the fingerprint of a configured embedder. `build_vector_store(config)` selects the store
  by name through the registry and passes only the settings the adapter takes.
- **Reason:** the pipeline (step 1.6) needs both to wire the store and the embedder together.

### D43. A setting the chosen store does not take is an error, never ignored
- **Decision:** `type: memory` with an explicitly set `vector_store.path` (YAML or environment) fails at
  config load ("remove path or use type: faiss"); the default path does not count as set. The
  factory also rejects any explicitly set `vector_store.*` setting that the chosen adapter's
  constructor does not take (for example `dsn` with faiss). Defaults an adapter does not use are
  not passed. Switching to the memory store through the environment therefore needs the `path`
  removed from the YAML as well.
- **Reason:** silently ignoring a configured path would let someone believe their index is
  persisted. The memory store was not made to honour `path`, because it would share its SQLite
  files with the FAISS store and opening one with the other would delete the other's rows.
- **Not changed:** the embedder factory still leaves out settings the `fake` embedder does not take
  (it is a test double that only uses `dim`); real embedders take all of them.

## 2026-12-03 (Step 1.5)

### D44. BM25 formula, parameters, text and analyzer
- **Decision:** `Bm25Index` scores `idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * dl / avgdl))` with the Lucene
  IDF `ln(1 + (N - n + 0.5) / (n + 0.5))`; a repeated query term counts once per repetition;
  statistics cover the whole index, not the filtered part. Defaults `k1 = 0.9`, `b = 0.4` (the
  values BEIR-style Pyserini baselines use, so SciFact numbers are comparable); both are in
  `keyword_index` config. It indexes `chunk.embed_text` (title and heading path count). The
  analyzer is NFC, case-fold, `\w+` words, no stemming, no stop words. Equal scores keep insertion
  order. It is in-memory only (rebuilt from the chunk store when needed); `stats()` exposes size.
- **Reason:** ranking is identical with or without the `(k1 + 1)` factor; keeping it makes scores
  comparable across `k1`.

### D45. The test oracle is bm25s, not rank-bm25
- **Decision:** rank-bm25 does not use the Lucene IDF, so the oracle is `bm25s` (`method="lucene"`,
  float64), a dev-only dependency. Its source shows the same IDF but a term-frequency part without
  `(k1 + 1)`, so the test compares our scores with its scores times `(k1 + 1)` and the rankings
  exactly (documents with scores equal to float precision may swap). Both sides get the same
  tokens. Checked on 200 random documents with 4 parameter sets, repeated and unknown query
  terms, and again after deletes and a replacement. Mutations (a plain IDF, a skewed length
  normalisation) make these tests fail.
- **Reason:** the plan's oracle could not be used as written.

### D46. Plan changes
- **Decision:** step 1.6's ingestion calls `store.save()` after each batch. The factory now also
  builds the keyword index and rejects explicit settings the adapter does not take (D43).

## 2026-12-05 (Step 1.6)

### D47. Two additions to the VectorStore port
- **Decision:** `list_chunks(index)` returns every chunk, oldest first, and
  `check_embedder(index, fingerprint)` raises `EmbedderMismatchError` if the index was built with
  another embedder (an index never built passes). Both stores implement them; the contract suite
  covers them.
- **Reason:** core code depends only on the ports. The keyword index is rebuilt from the chunks the
  store holds, and the embedder record lives inside the store.

### D48. Keyword index at start-up
- **Decision:** `search --mode bm25` fills an empty `Bm25Index` from `store.list_chunks` for the
  queried index only. A rebuilt index returns the same chunks and scores as the one filled during
  ingestion. Dense search does not build it.

### D49. Ingestion (not yet incremental)
- **Decision:** batches of 64 documents. The embedder is checked before anything else; each batch
  is chunked and embedded before any delete; then the documents' old chunks are deleted, the new
  ones added to both indexes, and `save()` called. Re-ingesting replaces, so it is idempotent, but
  documents removed from the source stay until step 5.1. A repeated document ID within a batch is
  refused.

### D50. Files and the command line
- **Decision:** directories are walked in sorted order without hidden files or folders, using the
  configured loaders; other files are listed as skipped. A named file no loader accepts, or a
  missing path, is an error. A file that fails to load is reported, the others continue, and the
  exit code is 1. The document ID is the path as given, so ingest a source the same way each time.
  `search` defaults to dense mode and 5 results. `configs/base.yaml` needed no change.

## 2026-12-05 (Step 1.6 fixes)

### D51. Only the writer cleans up on open
- **Decision:** the memory and FAISS stores delete nothing on open unless built with
  `recover=True`, which only `ragkit ingest` does. While a writer is replacing chunks, a reader's
  FAISS search looks further until it has `k` results with rows. One writer at a time.
- **Reason:** a search during an ingest treated the unsaved chunks as crash leftovers and deleted
  them.

### D52. Document IDs are relative to the ingest root (replaces the ID rule in D50)
- **Decision:** a file's ID is its path relative to the named directory, or its name if the file was
  named directly; `metadata.source` is the same. Two files in one run that would get the same ID are
  refused. Across runs, the same relative path from another root replaces the earlier document.
- **Reason:** relative and absolute spellings of one source stored it twice.

### D53. Property-test replay
- **Decision:** the test profile sets `print_blob=True`. The intermittent loader property test was
  reproduced as a Hypothesis deadline error (362 ms against 200 ms, 10 ms on replay). The deadline
  is unchanged pending the owner's decision.

## 2026-12-05 (Step 2.1)

### D54. Metric definitions
- **Decision:** retrieval metrics take a ranked list of IDs and an ID-to-grade map; grade 0 or
  missing is not relevant. A question with nothing relevant raises instead of scoring 0, so the
  caller leaves it out of retrieval averages. A ranking that repeats an ID is refused. nDCG uses the
  design's exponential gain by default and offers `gain="linear"` (trec_eval, published BEIR
  numbers); they differ only on graded labels. Span offsets are half-open: a chunk containing a
  whole span scores 2, one overlapping it 1. Recall and ideal DCG over spans count every relevant
  chunk in the index. Abstention ratios with an empty denominator are `None`.
- **Open for step 2.3:** which gain to report for NFCorpus.

### D55. Statistics
- **Decision:** percentile bootstrap, 10,000 resamples, seed 0, drawn in blocks to bound memory
  (same result). `paired_bootstrap` resamples the differences, which equals the design's code.
  Cohen's kappa is unweighted and raises when both raters use one single label for everything.

### D56. Schemas and oracle
- **Decision:** `EvidenceSpan` without offsets is document-level evidence with a `relevance` grade.
  `RunRecord` has no defaults, so a results row cannot omit a required field. The test oracle for
  nDCG, recall and reciprocal rank is `pytrec_eval-terrier`, a dev-only dependency.

## 2026-12-05 (Step 2.1 follow-ups)

### D57. Linear nDCG gain is the default (replaces that part of D54)
- **Decision:** `ndcg_at_k` uses `gain="linear"` unless asked for `"exponential"`.
- **Reason:** comparable with trec_eval and published BEIR numbers; owner's decision.

### D58. One writer per index directory
- **Decision:** `ragkit ingest` holds an OS lock on `<vector_store.path>/ingest.lock` from before
  it opens the FAISS store until it finishes; a second ingest fails at once. The system releases
  the lock if the process dies. `search` takes no lock. Library code that ingests should use
  `ragkit.stores.factory.ingest_lock`. New dependency: `filelock`.

### D59. Test and check settings
- **Decision:** `deadline=None` on `test_rendered_markdown_parses_back_to_the_same_blocks` only.
  `uv run mypy eval` is part of the full check, CI and pre-commit.

### D60. Chunker comparison
- **Decision:** compare chunkers on document-level metrics, span recall at an equal token budget
  and answer quality. The token-budget span-recall metric is built in step 9.3.

## 2026-12-05 (Step 2.2)

### D61. BEIR source and layout
- **Decision:** corpus and queries come as Parquet from `BeIR/<name>`, test judgments from
  `BeIR/<name>-qrels/test.tsv`, each pinned to a commit hash, converted once into
  `data/benchmarks/<name>/{corpus.jsonl, queries.jsonl, qrels.tsv}`. All three are CC BY-SA 4.0
  and are not committed. `huggingface-hub` and `pyarrow` are listed in the `eval` extra.
- **Counts (match the dataset cards):** SciFact 5,183 documents and 300 queries; NFCorpus 3,633
  and 323; FiQA 57,638 and 648 (38 FiQA documents have neither title nor text).

### D62. Evaluation queries and documents
- **Decision:** the evaluation queries are those with at least one positive judgment. A document
  with a title but no text uses the title as its text, so it can be retrieved. Evidence is
  document-level with the benchmark's score as `relevance`. BEIR's `score()` returns nothing: it
  has no answer-level scorer.

### D63. Frozen splits
- **Decision:** queries are ordered by SHA-256 of `"0:<id>"`; the first 30% (rounded) are dev:
  SciFact 90/210, NFCorpus 97/226, FiQA 194/454. An existing split file is never rewritten; data
  or revision that does not match it is an error.

### D64. `bench prepare` does not build an index
- **Decision:** it downloads, converts and freezes the split. The index depends on the config, so
  the runner (step 2.3) builds or reuses it (design 13.5, step 2). Design 15.2's comment says
  prepare builds the index.

## 2026-12-05 (Step 2.3)

### D65. FiQA judgments on empty documents
- **Decision:** kept, because published numbers include them. 1 of FiQA's 1,706 positive judgments
  points at one of the 38 empty documents; it affects one dev query (5206), which has five other
  relevant documents, so its recall can be at most 5/6.

### D66. `extends` and `retrieval.sources`
- **Decision:** a YAML file may name a parent in `extends` (relative to itself) and state only what
  differs; mappings merge, lists and other values are replaced, secrets are refused in every file.
  `retrieval.sources` lists `dense`, `keyword` or both (default both). Neither key is in the design.

### D67. Benchmark runner
- **Decision:** B0 and B1 use the fixed chunker (structure-aware chunks enter the ladder at B4).
  Documents are ranked by their best chunk, to depth 100. Metrics: nDCG@10 (linear), MRR@10,
  Recall@10, Recall@100, each with a bootstrap interval. A keyword run builds BM25 in memory and
  embeds nothing. A dense run's index is named `bench-<benchmark>-<hash of chunker, embedder and
  documents>@<index_version>`, saved every 512 documents, and marked complete only at the end.
- **Decision:** `--split all` is refused for anything but a keyword-only config.
- **Decision:** a results row also records `config_name`. `git_commit` gets `-dirty` when code or
  configuration differs from the commit; files under `docs/` and `eval/results/` do not count.
- **Decision:** per-question outputs stay local (gitignored); `eval/results/runs.jsonl` is
  committed.

### D68. `split all` for the dense sanity check (replaces that part of D67)
- **Decision:** `all` is allowed for any single retriever, BM25 or dense, with a printed warning,
  and refused for combinations. It reproduces a published number and decides nothing.

### D69. English analyzer for BM25
- **Decision:** `keyword_index.analyzer: plain | english`. `english` removes Lucene's 33 English
  stop words, then applies the original Porter stemmer (`snowballstemmer`, new dependency). Unlike
  Lucene's `EnglishAnalyzer` it does not strip possessive `'s` first, and Lucene's Porter code
  departs slightly from the 1980 algorithm.
- **Rule for the default, fixed before any `english` run:** on `dev` of SciFact, NFCorpus and FiQA
  only, take `english` if its mean paired nDCG@10 difference over the three is positive and no
  dataset has a paired 95% interval entirely below zero; otherwise keep `plain`.

### D70. `english` is the default analyzer
- **Result on `dev`** (commit `55d2c32`), paired nDCG@10 difference, `english` minus `plain`:
  SciFact +0.021 [-0.015, +0.060], NFCorpus +0.013 [-0.008, +0.035], FiQA +0.004
  [-0.018, +0.027]; mean +0.013. No interval on nDCG@10 excludes zero. Recall@100 rises on all
  three, with intervals above zero (+0.056, +0.014, +0.037).
- **Decision:** by the rule in D69, `keyword_index.analyzer` defaults to `english`, so
  `b0-bm25.yaml` now uses it. `b0-bm25-plain.yaml` keeps the earlier behaviour.


## 2026-12-05 (Step 2.4)

### D71. The retrieval source is called `bm25`
- **Decision:** `retrieval.sources` accepts `bm25` and `dense`, as design 7 writes it (the user
  chose this). It replaces the name `keyword` of D66. Config hashes change.

### D72. Hybrid retrieval and its benchmark depth
- **Decision:** `HybridRetriever` follows design 11.1; its dense side refuses an index built with
  another embedder, and a query carrying user groups is refused until access control exists
  (step 7.1), because `with_acl` is not defined yet.
- **Decision:** `b2-hybrid.yaml` sets `per_source_k: 200` (serving default: 50), the number of
  chunks B0 and B1 first ask for, so all three rank about 100 documents. Fixed before any B2 run;
  not tuned.
- **Decision:** a document is ranked by its best fused chunk. The runner refuses a
  `query_transform` or a fusion other than `rrf` instead of ignoring it.

### D73. Comparison report
- **Decision:** `bench report` shows the latest run per ladder step (config names like
  `b2-hybrid`; `--config-name` picks others) on `dev`, against the first as baseline. Paired
  nDCG@10 and Recall@100 differences and the questions that gained or lost every relevant document
  in the top 10 need the local per-question outputs. Runs from different commits are flagged.

## 2026-12-05 (Step 3.1)

### D74. OpenAI is the default LLM; Ollama is a config
- **Decision** (user): `llm` defaults to `https://api.openai.com/v1` with `gpt-6-luna`, the
  cheapest current model that is not deprecated (`gpt-5-nano` is cheaper but deprecated).
  `configs/ollama.yaml` selects a local model. This differs from design 7 and the plan, which say
  Ollama by default.
- **Prices** per million tokens, standard tier up to 272K prompt tokens, read on 2026-12-05 from
  https://developers.openai.com/api/docs/pricing and
  https://developers.openai.com/api/docs/models/gpt-6-luna: input $0.10, cached input $0.01,
  cache write $0.125 (1.25 x input), output $0.50.
- `reasoning_effort: none`, so no reasoning tokens use up the answer's token limit.
- The judge's `llm` section is unchanged (a local placeholder) until step 4.4.

### D75. `.env`
- **Decision:** commands read the `RAG__` entries of `./.env` (or the file `RAGKIT_ENV_FILE`
  names; empty for none). The environment beats it and it beats the YAML. Empty entries are
  ignored. The library reads it only when asked (`load_config(env_file=...)`), and tests never do.

### D76. LLM client behaviour
- **Decision:** 429, 5xx and failed connections are retried (backoff 0.5 s doubling, up to 30 s,
  with jitter; `Retry-After` wins). A request that timed out is not retried, because it may still be
  billed. Cost is unknown, not zero, for a model without a price or a call without usage.
- A key is sent only over https or to this machine; `use_api_key: false` never sends it. Keys are
  removed from error messages, and tracebacks do not show local variables.
- `Completion` is unchanged; the client returns a subclass with cached tokens and cost.


## 2026-12-05 (Step 3.2)

### D77. Context assembly
- **Decision:** `generation.context_max_tokens` (3000) limits the numbered sources, counted with
  the chunker's tokenizer, so it is close to the LLM's count but not exact. The budget cuts from the
  bottom of the ranking (a smaller lower chunk never replaces a higher one). The best chunk is kept
  even if it alone is over budget, with a warning. Five full-size chunks fit in the default.
- A source's header is `title > section`, read from the chunk's embed text, so existing indexes
  need no rebuild.
- `<sources>` tags inside a source are rewritten to `(sources)`, so a document cannot close the
  block and pose as instructions.
- `PromptBuilder.build` returns the messages **and** the sources used, because `[n]` must map to the
  chunks that survived the budget. Design 6.4 shows it returning messages only.

### D78. Prompt version
- **Decision:** `generation.prompt: answer_v1` names a file in `ragkit/generate/prompts/`, and the
  name is in the config hash. A changed prompt needs a new file; a test holds `answer_v1` to the
  exact text of design 12.2. Neighbour expansion (design 12.1, optional) is not built.

### D79. Reading citations
- **Decision:** `[1][3]` and `[1, 3]` count; brackets inside code do not. A number outside the
  provided sources is reported as invalid. A reply counts as `NOT_FOUND` when it begins with that
  word (quoted, bold or followed by an explanation after punctuation or on a later line); a sentence
  such as "NOT_FOUND is returned when ..." is an answer.

## 2026-12-06 (Step 3.3)

### D80. The pipeline and the stages not built yet
- **Decision:** `RAGPipeline` runs retrieve, rerank (optional), generate, parse citations, verify
  (optional). The reranker and verifier are slots for steps 4.1 and 4.3. `reranker.type` now
  defaults to `none` (design 7 shows `cross-encoder`): a config must not name a stage that does not
  run, because the config hash would then describe something else. `cross-encoder` is refused as an
  unknown reranker until step 4.1, which switches the default back. `query_transform` is refused
  the same way. The abstention threshold needs reranker scores, so it comes with step 4.2; for now
  the pipeline abstains when nothing is retrieved or the model replies `NOT_FOUND`.
- Abstentions answer `Not found in the documents.`; the model's `NOT_FOUND` still reports its tokens.
- A reply that is empty is an error, not an answer. A reply cut off at the token limit is answered
  and marked `usage.truncated`. Citations of sources that were not given are left out of
  `citations` and counted in `usage.invalid_citations`. `usage.cost_usd` is absent when unknown.

### D81. Retrieval from configuration and tracing
- **Decision:** `CollectionRetriever` serves any collection of one configuration: the retriever
  (dense, bm25 or hybrid, as `retrieval.sources` says) and its embedder are built at the
  collection's first question, and BM25 is rebuilt in memory from the stored chunks. A collection
  with no chunks gives no results without loading a model. Documents ingested later are seen by a
  new process, not a running one.
- `Tracer.trace()` returns one `Trace` per question (timings in ms per stage, trace ID), so
  concurrent questions never mix. The design's shared `tracer.summary()` would. OpenTelemetry
  export is step 6.3.
- Ingesting a file by name and then its folder stores two copies under different document IDs
  (`handbook.md`, `folder/handbook.md`); incremental ingestion with a manifest is step 5.1.

## 2026-12-06 (Step 3.4)

### D82. Index generations and reload
- **Decision:** `VectorStore` gains `generation(index)` and `refresh(index)`. The generation is a
  counter in `index-meta.sqlite` that `save()` raises for every index it changed (after the vector
  file is in place), so the writer's process and every reader see it. Saves that change nothing and
  deletes of unknown documents do not move it, and it never goes back, even if an index is rebuilt.
  `refresh` re-reads the saved index into a new object and swaps it in; for the in-process memory
  store it does nothing.
- `CollectionRetriever` compares the generation before every question (one SQLite read). When it
  moved, one question at a time rebuilds the collection (vectors, BM25 from the stored chunks) and
  swaps the result in; others wait for it, never see a half-built index, and a failed rebuild keeps
  the old state and is retried by the next question. The generation is read before the rebuild, so
  a save that lands during it triggers another reload. The embedder is not rebuilt, and
  collections with the same embedder settings share one loaded model.
- The rebuild (refresh, chunk listing, BM25) runs in a worker thread, so health checks and other
  collections keep being served during a reload.

### D83. The HTTP service
- **Decision:** `ragkit.api.server:app` reads `RAGKIT_CONFIG` (YAML), `.env` and the environment.
  `/healthz` is alive; `/readyz` is 503 `loading` until the default collection and its embedder are
  loaded (a first test embedding runs), `failed` with the cause if that raises; `/v1/*` return 503
  until then. A collection that is not the default loads at its first question.
- Requests reject unknown fields (so no `principal_groups` until step 7.1), blank or over-long
  questions, and collection names with `@`, `/` or over 64 characters, since `docs@v2` would name
  another version of the index. `k` is 1 to 200. `stream: true` answers 501 until step 6.1.
- An LLM failure is a 502 whose body does not repeat the provider's message (it is logged).
- Search answers with the chunks and scores as the pipeline's retriever returns them.

### D84. MultiHop-RAG scoring follows the benchmark's own code
- **Decision:** `accuracy` is the benchmark's rule (`qa_evaluate.py`): after lowercasing, a prediction
  is correct if it shares one whitespace-separated word with the gold answer; null questions use the
  same rule. Retrieval (`retrieval_evaluate.py`) is Hits@10, Hits@4, MAP@10 and MRR@10: the first ten
  chunks, a hit when a chunk contains a gold fact (spaces and newlines removed), over questions with
  evidence. Tests compare our functions with a copy of the official ones on random input.
- The rule is lenient ("Sam Altman" is right for "Sam Bankman-Fried"), so `strict_accuracy` (the whole
  gold answer as whole words, citation markers ignored) is recorded beside it; in the dev run the two
  differ by 0.6 points. Both are reported.
- The system's NOT_FOUND is scored as the benchmark's "Insufficient Information", since our fixed
  abstention text would never share a word with the gold. Null questions also get `null_abstained`;
  others get `false_abstention`.
- The official code states no licence; only its two small scoring rules are reproduced, in tests.

### D85. End-to-end benchmark runs
- **Decision:** `eval/e2e.py` runs each question through `RAGPipeline` over the persistent index
  (built once, reused), writes `outputs.jsonl` per question as it finishes, and appends the summary
  row last. `--limit N` takes a stable sample (SHA-256 of `limit:id`, so 50 is inside 100) and names
  the run `<config>-limitN`. `--estimate` prices the real prompts without calling the LLM: every
  input token as a cache write, times 1.3 for tokenizer differences, plus the full output allowance;
  actual cost was 66% (limit 50) and 61% (dev) of that ceiling.
- A 400, 401, 403 or 404 from the LLM stops the run (no row); other LLM failures are recorded and
  left out of the scores, and counted in the report.
- The dev/test split is stratified by question type (30% of each, SHA-256).
- Deviations from the plan: config `configs/bench/mh-b2-hybrid.yaml` (not `b2-hybrid.yaml`, which is
  the BEIR retrieval ladder), a short-answer prompt `answer_short_v1` (the scorer compares a word or
  entity), and each chunk's title carries the article's source and date, which comparison and
  temporal questions refer to.

### D86. Failed questions are retried, never dropped
- **Decision:** `bench run ... --retry-failed RUN_ID` asks again only the questions that run recorded
  as failed, with the same configuration hash, benchmark and split (anything else is refused), and
  records a new, whole run (n = the full split) with the old answers kept as they were. The old row
  stays in `runs.jsonl`; the new one is the result. Cost in the new row is the sum over all lines.
- The MultiHop-RAG dev run had five failures (two empty-message transport errors, three 60 s
  timeouts). `gpt-6-luna` latency has a long tail (p99 22 s, maximum 43 s), and a timed-out request
  is not retried inside the client because the provider may still bill it. All five answered in
  about 1.3 s on the retry. The default `llm.timeout_s` is now 120 s (the retry itself had to keep
  60 s, since the timeout is part of the configuration hash).
- Transport errors now name their exception class, since some carry no message.

### D87. Embeddings on the GPU where there is one
- **Decision:** `embedder.device` defaults to `auto`: `cuda` if torch can see a GPU, else `cpu`; an
  explicit value is passed on unchanged. On Windows `uv` takes torch from the PyTorch CUDA 13.2 index
  (`2.15.0+cu132`, needs a driver with CUDA 13.2 or later); on Linux and macOS it stays on the CPU
  index, so a fresh Linux clone downloads no CUDA wheels.
- The device is not part of an index's embedder fingerprint, so existing indexes stay valid and
  nothing was re-embedded. Checked on 300 SciFact passages: largest difference between CPU and GPU
  vectors 5.4e-07, smallest cosine 0.99999988, same top-10; a fresh GPU-built SciFact index with the
  dense config gives nDCG@10 0.7111, MRR@10 0.6807, Recall@10 0.8329 and Recall@100 0.9417, the same
  four numbers as the CPU row. 300 passages took 3.6 s on the RTX 3050 against 73 s on the CPU.
- Consequence: the Windows CI runner now downloads the CUDA wheel (2.1 GB, against 127 MB) and runs
  on its CPU. The configuration hash of every config changed with the device default, so rows made
  before this change cannot be continued with `--retry-failed`.

### D88. Conversations: a rewriting step in front of retrieval, one history per session
- **Decision:** a follow-up is rewritten into a standalone question by one short LLM call
  (`condense_v1`, `conversation.condense_when`: `auto` skips a message that already reads as
  standalone, `always` rewrites every turn with history); retrieval uses the rewrite, the answer
  prompt sees the last two turns marked "not a source", and only chunks retrieved in the current turn
  can be cited. If the rewrite is empty or over 120 words the original message is used.
  `QuestionCondenser.condense` returns a `Condensed` (text, skipped, cached, tokens, cost) rather than
  the bare string the design shows, so the cost of rewriting reaches the usage totals.
- Sessions live in SQLite (`ragkit/conversation/sessions.py`), expire after `ttl_s` (30 min) and keep
  `keep_turns` (20). A session belongs to the `user_id` that made it (default `anonymous`; the CLI
  uses `local`); another user's ID is refused (403). `user_id` is a request field until step 7.1
  replaces it with the authenticated user. `DELETE /v1/sessions/{id}` is idempotent.

### D89. MTRAG scoring and split
- Unanswerable tasks are scored by abstaining, not by the benchmark's text metrics; CONVERSATIONAL
  tasks count as answerable; BERTScore-based and judge metrics are not computed (decision: algorithmic
  only, no extra judge calls). History for a task is the reference turns, so a run does not depend on
  its own earlier answers. The split is of whole conversations, stratified by domain, frozen in
  `eval/splits/mtrag.json`; each corpus has its own index (built once, cached).
- A benchmark run passes each task's history itself and makes no session store.

### D90. CPU torch by default everywhere; CUDA is an opt-in extra (replaces the install part of D87)
- **Decision:** torch comes from the PyTorch CPU index on Linux and Windows (PyPI's macOS build is CPU
  already), so CI downloads the 127 MB CPU wheel on both runners. The `cuda` extra swaps in the CUDA
  13.2 build on Windows (`2.15.0+cu132`). `embedder.device: auto` and the new `reranker.device: auto`
  use the GPU wherever torch can see one.
- uv cannot say "CPU unless the extra is on" with torch also a base dependency (it resolved both
  indexes on Windows and refused). So the CPU torch is a default dependency group `cpu`, and the
  extra conflicts with that group. Commands: `uv sync --all-extras --no-extra cuda` (CI, everyone) and
  `uv sync --all-extras --no-group cpu` (a machine with an NVIDIA GPU). Plain `uv sync --all-extras`
  now fails with a clear message, because it turns `cuda` on. `uv sync --extra cuda` alone is not
  enough for the same reason; this is the one place the command differs from what was asked for.
- Checked on Windows: the CPU sync installs `2.15.0+cpu` (cuda False), the CUDA sync `2.15.0+cu132`
  (cuda True), and SciFact dense on the GPU still gives nDCG@10 0.7111.

### D91. The cross-encoder reranker (step 4.1)
- `ragkit/retrieve/rerank.py`: `CrossEncoderReranker` (default `cross-encoder/ms-marco-MiniLM-L-6-v2`)
  scores (question, passage) pairs in batches of `reranker.batch_size` on a worker thread, behind a
  lock like the embedder, and returns the same chunks with the model's score and source `rerank`.
  It reads each chunk's `embed_text` (title, heading path, text), what the embedder read. Equal
  scores keep their input order. `build_reranker(config.reranker)` is used by the pipeline and the
  benchmark runner; `reranker.type: fake` is for tests.
- In the benchmark runner the ranking is of documents, so the reranker gets the best chunk of each of
  the top `retrieval.candidates` documents (40) and returns them reordered; the ranking is at most
  40 documents long, so Recall@100 of a B3 row is not comparable with B0 to B2. A run with a
  reranker has no published number, so `--split all` is refused for it.
- Latency is recorded per question (mean, median, p95, and the rerank share) and printed by
  `bench run`; `--concurrency` sets the questions in flight (1 times one question; the default 4
  makes questions wait for the reranker's lock and inflates the figure about fourfold).

### D92. Step 4.1b: the reranker diagnosis, the per-document cap, logged context
- **Bug check passed.** The BEIR paper's BM25+CE row for SciFact is 0.688; ours, on the same recipe, is
  0.694. The runner allows `--split all` for a reranker only for that one config (BM25 alone,
  `retrieval.candidates: 100`); any other reranked config is still refused.
- `reranker.dtype: float16` (GPU only; refused on CPU) loads the model in half precision. v2-m3 (568M
  parameters) fits the 4 GB laptop GPU with `batch_size: 8`; rerank time is 1.3-1.7 s for 40
  passages.
- `generation.max_chunks_per_doc` (default none): when set, the prompt builder passes over a document's
  chunks beyond that many, and the pipeline asks the reranker for its whole ranking so the cap has
  chunks to choose from. The ranking and the retrieval metrics are unchanged. It is a context
  assembly setting, so it is in the config hash.
- Every end-to-end run now writes `context` (n, doc_id, chunk_id of the chunks the model was shown) to
  `outputs.jsonl`; `Answer.context` carries it (also when the model abstained; empty for a question
  whose LLM call failed). `ragkit bench context RUN...` reports the mean distinct articles in the
  prompt and how often all gold articles are there.
- Result: on dev, bge-reranker-v2-m3 is level with B2 on SciFact and NFCorpus and +0.072 on FiQA;
  bge-reranker-base and MiniLM are not better. On MultiHop-RAG the cap gives +0.063 accuracy, the
  reranker +0.086, both +0.141 (see results.md). The shipping default stays `reranker: none` until
  the user decides.
- A plain `uv run` replaces CUDA torch with the CPU build. On a GPU machine, set `UV_NO_SYNC=1` as a
  user environment variable after one `uv sync --all-extras --no-group cpu` (CLAUDE.md); a project
  `uv.toml` would have overridden `[tool.uv]` in `pyproject.toml`, so none was added.

### D93. Step 4.2: the abstention threshold, defaults, and the paid-run rule
- `generation.abstain_threshold` (default none; refused if set without a reranker, because there
  would be no scores to compare it with). The pipeline abstains without calling the LLM when the best
  reranker score is below it (`Answer.top_score` records that score; end-to-end runs write it as
  `top_score`). `configs/gpu.yaml` sets it to **0.046**, calibrated on MultiHop-RAG dev with
  bge-reranker-v2-m3: the highest threshold giving up on at most 0.5% of answerable questions. The
  first rule tried (at most 5%, giving 0.195) was rejected after replaying the finished run: it
  lowered accuracy from 0.743 to 0.730, because the LLM already refuses 89 of 90 null queries.
- The gate does not transfer to MTRAG (AUROC 0.574): its unanswerable tasks have relevant passages.
  That is recorded, not fixed; the model's own `NOT_FOUND` handles them.
- Calibration is on the dev split only (`eval calibrate-abstention` refuses test and all), makes no
  LLM call and records no benchmark run. `--scores-file` keeps the scores (the slow part) so that a
  sweep can be redone; `--threshold` shows another threshold; `--run` replays an end-to-end run.
- Defaults: `generation.max_chunks_per_doc: 2` in the base. The recorded baselines
  (`mh-b2-hybrid`, `mtrag-b2-hybrid*`) say `max_chunks_per_doc: null` so that their rows stay
  reproducible. `reranker.type` stays `none` in the base; `configs/gpu.yaml` adds
  bge-reranker-v2-m3 (fp16, cuda). The existing test that expected a default threshold of 0.15 was
  changed to expect none: 0.15 was a placeholder never applied to anything.
- Paid-run rule (CLAUDE.md): no paid API runs as per-step checks; verify with fakes, retrieval-only
  benchmarks or local Ollama; a paid run only when a result needs measuring (milestones), after the
  user says yes to the stated cost. This replaces the "under $0.50, go ahead" rule.

### D94. Step 4.3: citation verification

- Two checkers behind `CitationVerifier`: `llm-judge` (one call per answer, JSON verdicts; its own
  model optional) and `nli` (local cross-encoder, `nli-deberta-v3-base`). A reply that cannot be
  read is an error (API 502, a failed question in a benchmark), never "supported".
- A cited sentence is checked against the sources it cites; an uncited one against all sources; one
  citing only numbers that were not given is unsupported without asking.
- Policies: `flag` marks, `remove` drops unsupported sentences, `regenerate` asks once more with
  them named and never a third time. With no supported sentence the answer is not found (design
  12.4), under every policy.
- `verifier.type` stays `none` by default. The local runs show the NLI check giving up 10 of 16
  correct answers; turning a checker on waits for the validated judge (4.4) and a measurement on the
  real model.
- `Verification` gained `usage` and `initial` (the first answer's verdicts when a policy changed it).
  An existing test case that used `nli` as an unknown verifier now uses another name.

### D95. Step 4.4: the judge and its validation

- The judge grades correctness (0/1/2, the rubric of design 13.3) and, as design 12.4 asks,
  faithfulness per sentence, with its own prompt and the question given, so that a bare name is read
  as the answer. The user chose both. Prompts are versioned files in `eval/prompts/`.
- The rubric says "an answer to a question" instead of "about technical documentation", and states
  what the design left implicit: abstentions are scored by rule (2 if unanswerable, else 0).
  Rule-graded answers are left out of kappa, which would otherwise be inflated.
- Kappa is unweighted (design 13.3), with a bootstrap interval over items.
- About 50 labelled answers instead of the plan's 100 (the user's choice); expect a wide interval.
- The form and its items stay in `data/`; `eval/labels/` gets the labels, the judge's grades, the
  question IDs and the system's answers.
- A judge without a key of its own uses the answer model's key only on the same server.
- `Judge.grade` takes anything with a question, a reference answer and `answerable`, so that
  `ragkit/` does not import `eval/`.

### D96. End of week 4: the verifier stays off; the judge is usable with a known leniency

- `verifier.type` stays `none`: on gpt-6-luna the check loses 14 to 16 points of correct answers
  (both intervals exclude zero) by turning mostly correct answers into not found. Its gain in judged
  faithfulness is small and not paired.
- The judge's kappa is 0.60 (correctness) and 0.55 (faithfulness). Report judged metrics with these,
  and compare configurations by paired differences, not by the absolute `judge_correct`.
- Not done: a stricter rubric for partial answers (`judge_correctness_v2`). Tuning it on the same 50
  labels would overstate its agreement; it needs fresh labels, or a clear note that it was tuned.

### D97. Step 5.1: incremental ingestion with a manifest

- A manifest (SQLite beside the FAISS files; in memory for the memory store) records per document
  its source file and a fingerprint of its **stored chunks** (text, metadata, spans, headings). The
  design compared the document's content hash; that would miss a changed chunker, parser or front
  matter field. Chunking again is cheap, embedding is what is skipped.
- Unchanged also requires the store to hold exactly those chunks, so a lost index is rebuilt. For a
  changed document the entry is dropped before the store is touched and written after the save.
- A deleted document is one whose file is gone from a folder named in this run. Syncing one folder
  never removes another's documents. A file that fails to load keeps its old version.
- One copy per file (the issue noted in D81): a file keeps its ID, except that an ID got by naming
  the file alone is replaced by its ID within a folder ingested later.
- Behaviour change: two different files may no longer take the same ID across runs (before, the
  second silently replaced the first). It is an error naming both, raised before anything is written.
- If the named folder or file itself is deleted, the command reports "path not found" and its
  documents stay, unless `ingest --prune-missing` is given: it removes what came from that path and
  refuses a path nothing came from. Documents ingested before the manifest are never removed.
- `IngestPipeline` without a manifest behaves as before (the benchmark runner).

### D98. Step 5.2: pgvector store

- One `chunks` table for all indexes, with an untyped `vector` column (embedders differ in
  dimension) and one partial HNSW index per index name, created at its first save. Above 2,000
  dimensions pgvector cannot index, and search is exact.
- Inner product, as FAISS. Filtered searches are exact, so a selective filter still returns k. If
  large filtered indexes are too slow, pgvector's iterative index scans are the next thing to try.
- Writes are one transaction until `save()`. Readers see the last saved state, so the contract suite
  has per-store expectations for the three tests about a writer in progress (approved).
- The manifest lives in the same database and commits each change at once; entries are dropped
  before a write, so a lost write is redone. One ingest at a time per database (advisory lock).
- `RAG__VECTOR_STORE__DSN` is a secret: never dumped, hashed or repeated in errors, and ignored by
  the other store types. `localhost` can take seconds per connection with Docker on Windows (IPv6
  first); use `127.0.0.1`.
- Migrations are applied once per schema and ship inside the package, in
  `ragkit/stores/migrations/` (the plan names a top-level `migrations/`, which an installed wheel or
  image would not have). A test builds the wheel and migrates from the installed copy.
- Queries use a connection pool (`vector_store.pool_size`, default 8). An unsaved write holds one
  connection, and until the save the writer's own queries use it, so only the writer serialises.
- No password is written in any file, throwaway ones included: the test database and the CI service
  use trust authentication on a local port, and a test scans the repository for literal passwords.
  Commits c1200a3 to bdd3713 still contain the dummy password of the local test database.
- CI has an `integration` job with a `pgvector/pgvector:pg16` service.

### D99. Step 5.3: Docker and compose

- The worker is a one-shot `ragkit ingest` of the documents folder (chosen by the user); the design's
  queue consumer `ragkit.worker` arrives with the queue in step 7.1. Redis runs but nothing uses it
  until phases 6 and 7.
- Differences from the design's listings: packages are installed with `uv` from `uv.lock` (not
  unpinned `pip`); the API is published on 127.0.0.1 only, since it has no authentication; the
  database password is random, made by `deploy/init_env.py` into `deploy/.env` (not `rag`/`rag`);
  `migrate` (`ragkit migrate`) and `ollama-pull` are one-shot services.
- `/readyz` also asks the store each time, and answers 503 `unreachable` while it does not respond.
