# Decision log

Format: date, decision, reason. Newest at the bottom. Where the implementation plan and the design
document differ, the implementation plan wins.

## 2026-12-03

### D1. `ports.py` and `models.py` may import numpy
- **Decision:** `ragkit/ports.py` and `ragkit/models.py` import only the standard library, `typing`
  and `numpy` (vectors are `np.ndarray`). No other third-party imports.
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
