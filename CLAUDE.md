# ragkit — instructions for Claude Code

A modular RAG question-answering system with an evaluation harness and public-benchmark testing.
The full design is in `docs/design/rag_system.pdf`. The step-by-step plan is in
`docs/IMPLEMENTATION_PLAN.md`. Work through the plan one step at a time.

## How to work on a step

1. Read the step in `docs/IMPLEMENTATION_PLAN.md` and the design sections it names.
2. If anything in the step is ambiguous or conflicts with the design, stop and ask before coding.
3. Write the tests listed under "Tests first" and run them; they must fail for the right reason.
4. Implement until those tests pass.
5. Run the full check (below). Fix everything it reports.
6. Run the step's "Verify" commands and compare the output with what the step expects.
7. Report: files changed, test results, verify output, anything that differed from the plan.
8. Stop. Do not start the next step until the user says so.

## Full check (run after every step)

```
uv run ruff format --check .
uv run ruff check .
uv run mypy ragkit
uv run mypy eval
uv run pytest -q
```

All five must pass. Never mark a step done with a failing or skipped test.

## Rules

- Never weaken, delete or skip a test to make it pass. If a test seems wrong, say why and ask.
- If the same failure survives three fix attempts, stop and report what you tried.
- Unit tests never touch the network, paid APIs or real models. Use `FakeEmbedder`, `FakeLLM`
  and recorded HTTP responses. Mark tests that need models or network with
  `@pytest.mark.slow` or `@pytest.mark.network`; they are excluded from the default run.
- Paid API runs (OpenAI) are not a routine per-step check. Verify steps with fakes, retrieval-only
  benchmarks or the local Ollama model. Run a paid benchmark only when a result genuinely needs
  measuring (a milestone such as the end of week 4, the week-9 suite, an improvement cycle, the
  final runs), state its estimated cost, and wait for the user to say yes to that cost. Ask; never
  assume approval, and an earlier yes does not cover another run. Never print or log the key.
- Core logic in `ragkit/` depends only on `ragkit/ports.py`, never on a concrete adapter.
  Adapters register through `ragkit/registry.py`.
- Type hints everywhere; `mypy --strict` on `ragkit/` and `eval/`.
- Configuration comes from YAML plus environment variables (`RAG__SECTION__KEY`). No secrets in
  YAML, code, logs or Git. Secrets live in `.env` (gitignored).
- Downloaded datasets go in `data/` (gitignored). Never commit datasets, indexes or model weights.
- Every evaluation or benchmark run writes a results row with config hash, git commit, index
  version, model IDs, dataset split, metrics with 95% bootstrap intervals, tokens and cost.
- Small commits, one per step, message `step X.Y: <summary>`.
- Windows and Linux must both work: use `pathlib`, no shell-specific scripts in Python code.

## Environment

- Python 3.12 via `uv` (newer Python versions may lack wheels for PyTorch and FAISS).
- `uv sync --all-extras --no-extra cuda` installs everything with CPU torch (what CI uses); extras: `server`,
  `faiss`, `pgvector`, `redis`, `eval`, `connectors`. Plain `--all-extras` fails: it turns on `cuda`.
- torch is the CPU build everywhere by default. For a Windows machine with an NVIDIA GPU,
  `uv sync --all-extras --no-group cpu` installs the CUDA 13.2 build instead (`cuda` extra, needs a
  driver with CUDA 13.2). `embedder.device: auto` uses the GPU when torch sees one.
- A plain `uv run` syncs the environment to the default (CPU torch) and replaces the CUDA build. On a
  GPU machine, sync once with the CUDA command above and set the user environment variable
  `UV_NO_SYNC=1` (`setx UV_NO_SYNC 1` on Windows, then open a new terminal): `uv run` then never
  syncs, so the CUDA build stays. Run the sync command again after a dependency change. CI is
  unaffected, since the variable is not in the repository.
- Local LLM for development: Ollama (OpenAI-compatible endpoint at `http://localhost:11434/v1`).

## Layout

```
ragkit/        library (models, ports, registry, config, pipeline, adapters)
eval/          metrics, judge, stats, runner, benchmarks/ adapters
configs/       base.yaml, experiments/, bench/
tests/         unit/ property/ contract/ integration/ security/ fixtures/
docs/          design/, IMPLEMENTATION_PLAN.md, results.md, decisions.md
deploy/        docker/, compose.yaml
```
