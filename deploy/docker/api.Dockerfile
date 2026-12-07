# The API and the ingest worker share this image (design 21.1). Build from the repository root.
# Packages come from uv.lock, so the image holds the versions that were tested, with CPU torch.
FROM ghcr.io/astral-sh/uv:0.13.4 AS uv

FROM python:3.12-slim AS build
COPY --from=uv /uv /usr/local/bin/uv
WORKDIR /app
ENV UV_PROJECT_ENVIRONMENT=/opt/venv UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never UV_NO_CACHE=1
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project --extra server --extra pgvector --extra redis
COPY ragkit ./ragkit
COPY eval ./eval
RUN uv sync --frozen --no-dev --no-editable --extra server --extra pgvector --extra redis

FROM python:3.12-slim
WORKDIR /app
# settings come from the environment only: there is no .env in a container
ENV PATH=/opt/venv/bin:$PATH HF_HOME=/models PYTHONUNBUFFERED=1 RAGKIT_ENV_FILE=
COPY --from=build /opt/venv /opt/venv
COPY configs ./configs
COPY deploy/config ./deploy/config
RUN useradd --system --uid 10001 rag && mkdir -p /models /app/data && chown rag /models /app/data
RUN ragkit --help > /dev/null
USER rag
EXPOSE 8000
CMD ["uvicorn", "ragkit.api.server:app", "--host", "0.0.0.0", "--port", "8000"]
