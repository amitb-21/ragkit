# ragkit

A modular retrieval-augmented generation (RAG) question-answering system with an evaluation
harness and public-benchmark testing.

> Status: project skeleton (Step 0.1). Quick start, results and limitations are added later.

## Development

```
uv sync --all-extras --no-extra cuda   # CPU torch; on a machine with an NVIDIA GPU use
                                        # `uv sync --all-extras --no-group cpu` for CUDA torch
uv run ruff format --check .
uv run ruff check .
uv run mypy ragkit
uv run mypy eval
uv run pytest -q
```

See `docs/design/rag_system.pdf` for the design and `docs/IMPLEMENTATION_PLAN.md` for the plan.
