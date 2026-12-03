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
