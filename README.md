# ragkit

A modular retrieval-augmented generation (RAG) question-answering system with an evaluation
harness and public-benchmark testing.

## Quick start (Docker)

Needs Docker and [uv](https://docs.astral.sh/uv/). From the repository root, three commands:

```
uv run --no-project deploy/init_env.py --local-llm
docker compose -f deploy/compose.yaml up -d --build
curl -X POST http://127.0.0.1:8000/v1/ask -H "Content-Type: application/json" -d "{\"question\": \"How many days of annual leave do full-time staff get?\"}"
```

(In Windows PowerShell, type `curl.exe` and put the JSON in single quotes.)

The first command writes `deploy/.env` with a random database password. The second starts the API,
PostgreSQL, Redis and a local model, and ingests `deploy/sample-docs/`. The first start downloads
several GB. Check `http://127.0.0.1:8000/readyz`; the sample documents are searchable once the
`worker` container has exited (`docker compose -f deploy/compose.yaml logs worker`).

- **Your own documents:** set `RAGKIT_DOCS` to a folder (in `deploy/.env`), then
  `docker compose -f deploy/compose.yaml run --rm worker`. Run it again after changes.
- **Hosted model (paid):** leave out `--local-llm` and add `RAG__LLM__API_KEY` to `deploy/.env`.
- **Stop:** `docker compose -f deploy/compose.yaml down` (add `-v` to delete the data).
- **Password errors:** the database keeps the password it was first created with. If `deploy/.env`
  was deleted or the stack was started from another copy, remove the data with `down -v`.

The API listens on this machine only: it has no authentication yet.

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
