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
