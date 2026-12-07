"""``/readyz`` also says when the store stops being reachable (design 21.4), and ``ragkit migrate``
prepares the database before the service starts (step 5.3)."""

from __future__ import annotations

import time
from pathlib import Path

from fastapi.testclient import TestClient
from typer.testing import CliRunner

from ragkit.api.server import create_app
from ragkit.cli import app
from ragkit.config import AppConfig
from ragkit.generate.context import PromptBuilder
from ragkit.generate.llm.fake import FakeLLM
from ragkit.models import Query, ScoredChunk
from ragkit.pipeline import PipelineConfig, RAGPipeline
from ragkit.tokenize import WordTokenizer


class Retriever:
    down = False

    async def retrieve(self, query: Query, k: int) -> list[ScoredChunk]:
        return []

    async def check(self, collection: str) -> None:
        if self.down:
            raise OSError("connection to server at db, password made-up, failed")


def test_readyz_follows_the_store() -> None:
    retriever = Retriever()
    built = RAGPipeline(retriever, PromptBuilder(WordTokenizer()), FakeLLM([]), PipelineConfig())
    with TestClient(create_app(config=AppConfig(), pipeline=built)) as client:
        for _ in range(200):
            if client.get("/readyz").status_code == 200:
                break
            time.sleep(0.05)
        assert client.get("/readyz").status_code == 200
        retriever.down = True
        answer = client.get("/readyz")
        assert answer.status_code == 503 and answer.json()["status"] == "unreachable"
        assert "made-up" not in answer.text  # the cause goes to the log, not to whoever asks
        assert client.get("/healthz").status_code == 200
        retriever.down = False
        assert client.get("/readyz").status_code == 200


def test_migrate_has_nothing_to_do_for_a_store_without_a_database(tmp_path: Path) -> None:
    config = tmp_path / "c.yaml"
    config.write_text("vector_store: { type: memory }\n", encoding="utf-8")
    done = CliRunner().invoke(app, ["migrate", "--config", str(config)])
    assert done.exit_code == 0 and "nothing to migrate" in done.output, done.output
