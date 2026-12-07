"""The HTTP service (design 17), with fakes; and a server that follows a changing index."""

from __future__ import annotations

import asyncio
import threading
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from ragkit.api.server import app as module_app
from ragkit.api.server import create_app
from ragkit.cli import app as cli_app
from ragkit.config import AppConfig, load_config
from ragkit.generate.context import PromptBuilder
from ragkit.generate.llm.base import LLMError
from ragkit.generate.llm.fake import FakeLLM
from ragkit.generate.verify import LLMVerifier
from ragkit.models import Chunk, Completion, Message, Query, ScoredChunk
from ragkit.pipeline import PipelineConfig, RAGPipeline
from ragkit.tokenize import WordTokenizer

ROOT = Path(__file__).resolve().parents[2]
DOCS = ROOT / "tests" / "fixtures" / "docs"


def chunk(n: int, text: str = "A certificate is due within 3 days.") -> Chunk:
    return Chunk(
        f"c{n}",
        f"doc{n}.md",
        text,
        f"Handbook > Leave > Sick\n\n{text}",
        10 * n,
        10 * n + 5,
        heading_path=("Leave", "Sick"),
    )


class FakeRetriever:
    def __init__(self, count: int = 3, hold: threading.Event | None = None) -> None:
        self.results = [ScoredChunk(chunk(n), 1.0 / n, "rrf") for n in range(1, count + 1)]
        self.queries: list[Query] = []
        self.hold = hold
        self.fail = False

    async def warm(self, collection: str) -> None:
        if self.fail:
            raise ValueError("index 'docs@v1' was built with another embedder")
        if self.hold is not None:
            await asyncio.to_thread(self.hold.wait, 10)

    async def retrieve(self, query: Query, k: int) -> list[ScoredChunk]:
        self.queries.append(query)
        return self.results[:k]


class BrokenLLM(FakeLLM):
    async def complete(
        self, messages: Sequence[Message], *, max_tokens: int, temperature: float = 0.0
    ) -> Completion:
        raise LLMError("upstream said sk-secret-0000 is bad")


def build(retriever: FakeRetriever, llm: FakeLLM | None = None) -> RAGPipeline:
    prompt = PromptBuilder(WordTokenizer(), context_chunks=2)
    settings = PipelineConfig(candidates=5, context_chunks=2)
    return RAGPipeline(retriever, prompt, llm or FakeLLM(default="Within 3 days [2]."), settings)


def wait_ready(client: TestClient) -> None:
    for _ in range(200):
        if client.get("/readyz").status_code == 200:
            return
        time.sleep(0.05)
    raise AssertionError(f"never ready: {client.get('/readyz').text}")


@pytest.fixture
def retriever() -> FakeRetriever:
    return FakeRetriever()


@pytest.fixture
def client(retriever: FakeRetriever) -> Any:
    with TestClient(create_app(config=AppConfig(), pipeline=build(retriever))) as test_client:
        wait_ready(test_client)
        yield test_client


# --- /v1/ask ----------------------------------------------------------------------------------


def test_ask_answers_in_the_documented_shape(client: TestClient, retriever: FakeRetriever) -> None:
    done = client.post("/v1/ask", json={"question": "When is it due?", "collection": "demo"})
    assert done.status_code == 200
    body = done.json()
    assert set(body) == {"answer", "status", "citations", "timings_ms", "usage", "trace_id"}
    assert (body["answer"], body["status"]) == ("Within 3 days [2].", "answered")
    assert body["citations"] == [
        {
            "n": 2,
            "doc_id": "doc2.md",
            "title": "Handbook",
            "section": "Leave > Sick",
            "start": 20,
            "end": 25,
            "supported": None,
        }
    ]
    assert list(body["timings_ms"]) == ["retrieve", "generate"]
    assert body["usage"]["input_tokens"] > 0 and body["trace_id"]
    assert retriever.queries == [Query("When is it due?", "demo")]


def test_ask_defaults_the_collection_and_passes_the_filter(
    client: TestClient, retriever: FakeRetriever
) -> None:
    done = client.post(
        "/v1/ask",
        json={"question": "q?", "filter": {"equals": {"owner": "HR"}, "any_of": {"acl": ["a"]}}},
    )
    assert done.status_code == 200
    (query,) = retriever.queries
    assert query.collection == AppConfig().collection
    assert query.filter is not None
    assert dict(query.filter.equals) == {"owner": "HR"}
    assert {k: list(v) for k, v in query.filter.any_of.items()} == {"acl": ["a"]}
    assert query.principal_groups == frozenset()  # nobody can claim a group yet


def test_ask_says_not_found_when_nothing_is_retrieved() -> None:
    with TestClient(create_app(config=AppConfig(), pipeline=build(FakeRetriever(0)))) as client:
        wait_ready(client)
        body = client.post("/v1/ask", json={"question": "q?"}).json()
    assert (body["status"], body["citations"], body["usage"]) == (
        "not_found",
        [],
        {},
    )


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"question": ""},
        {"question": "   "},
        {"question": "x" * 4001},
        {"question": "q", "collection": ""},
        {"question": "q", "collection": "docs@v2"},
        {"question": "q", "collection": "../secrets"},
        {"question": "q", "collection": "a" * 65},
        {"question": "q", "principal_groups": ["hr"]},
        {"question": "q", "filter": {"equals": ["not", "a", "mapping"]}},
        {"question": "q", "filter": {"or": {}}},
        {"question": 12},
    ],
)
def test_invalid_input_is_a_422_and_never_reaches_the_pipeline(
    client: TestClient, retriever: FakeRetriever, payload: dict[str, Any]
) -> None:
    assert client.post("/v1/ask", json=payload).status_code == 422
    assert retriever.queries == []


def test_streaming_is_not_available_yet(client: TestClient) -> None:
    done = client.post("/v1/ask", json={"question": "q?", "stream": True})
    assert done.status_code == 501
    assert "6.1" in done.json()["detail"]


def test_an_llm_failure_is_a_502_that_does_not_repeat_what_the_provider_said() -> None:
    pipeline = build(FakeRetriever(), BrokenLLM())
    with TestClient(create_app(config=AppConfig(), pipeline=pipeline)) as client:
        wait_ready(client)
        done = client.post("/v1/ask", json={"question": "q?"})
    assert done.status_code == 502
    assert "sk-secret" not in done.text and "upstream" not in done.text


def test_an_answer_that_cannot_be_verified_is_a_502_not_an_unchecked_answer() -> None:
    pipeline = build(FakeRetriever(), FakeLLM(["Yes [1].", "no verdict here"]))
    pipeline.verifier = LLMVerifier(pipeline.llm)
    with TestClient(create_app(config=AppConfig(), pipeline=pipeline)) as client:
        wait_ready(client)
        done = client.post("/v1/ask", json={"question": "q?"})
    assert done.status_code == 502 and "verified" in done.json()["detail"]
    assert "Yes [1]." not in done.text


# --- /v1/search -------------------------------------------------------------------------------


def test_search_returns_chunks_and_scores(client: TestClient, retriever: FakeRetriever) -> None:
    body = client.post("/v1/search", json={"question": "q?", "collection": "demo", "k": 2}).json()
    assert [hit["chunk_id"] for hit in body["results"]] == ["c1", "c2"]
    assert body["results"][0] == {
        "chunk_id": "c1",
        "doc_id": "doc1.md",
        "text": "A certificate is due within 3 days.",
        "score": 1.0,
        "source": "rrf",
        "heading_path": ["Leave", "Sick"],
        "start": 10,
        "end": 15,
    }
    assert set(body["timings_ms"]) == {"retrieve"}
    assert retriever.queries == [Query("q?", "demo")]


@pytest.mark.parametrize("k", [0, -1, 201, "ten"])
def test_search_refuses_a_silly_k(client: TestClient, k: Any) -> None:
    assert client.post("/v1/search", json={"question": "q?", "k": k}).status_code == 422


# --- health and readiness ---------------------------------------------------------------------


def test_readiness_is_false_until_the_stores_are_loaded() -> None:
    hold = threading.Event()
    pipeline = build(FakeRetriever(hold=hold))
    with TestClient(create_app(config=AppConfig(), pipeline=pipeline)) as client:
        assert client.get("/healthz").json() == {"status": "ok"}  # alive all along
        loading = client.get("/readyz")
        assert (loading.status_code, loading.json()) == (503, {"status": "loading"})
        assert client.post("/v1/ask", json={"question": "q?"}).status_code == 503
        assert client.post("/v1/search", json={"question": "q?"}).status_code == 503
        hold.set()
        wait_ready(client)
        assert client.get("/readyz").json() == {"status": "ready"}
        assert client.post("/v1/search", json={"question": "q?"}).status_code == 200


def test_a_store_that_cannot_be_loaded_keeps_the_service_unready_and_says_why() -> None:
    failing = FakeRetriever()
    failing.fail = True
    with TestClient(create_app(config=AppConfig(), pipeline=build(failing))) as client:
        for _ in range(100):
            body = client.get("/readyz").json()
            if body["status"] != "loading":
                break
            time.sleep(0.05)
        assert client.get("/readyz").status_code == 503
        assert body["status"] == "failed" and "another embedder" in body["detail"]
        assert client.get("/healthz").status_code == 200


def test_the_openapi_page_lists_both_endpoints(client: TestClient) -> None:
    paths = client.get("/openapi.json").json()["paths"]
    assert {"/v1/ask", "/v1/search", "/healthz", "/readyz"} <= set(paths)
    assert "post" in paths["/v1/ask"] and "post" in paths["/v1/search"]
    assert client.get("/docs").status_code == 200


def test_the_service_builds_its_pipeline_from_the_configured_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "cfg.yaml"
    path.write_text(
        "chunker: { tokenizer: words, max_tokens: 80, min_tokens: 20 }\n"
        "embedder: { type: fake, model: fake, dim: 32, cache_path: null }\n"
        f"vector_store: {{ type: faiss, path: '{(tmp_path / 'indexes').as_posix()}' }}\n"
        "llm: { base_url: 'http://localhost:11434/v1', model: local, use_api_key: false }\n"
        "collection: demo\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("RAGKIT_CONFIG", str(path))
    with TestClient(module_app) as client:
        wait_ready(client)
        body = client.post("/v1/search", json={"question": "anything?"}).json()
    assert body["results"] == []  # an empty collection is not an error


def test_a_broken_configuration_stops_the_service_at_start(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "cfg.yaml"
    path.write_text("nonsense: 1\n", encoding="utf-8")
    monkeypatch.setenv("RAGKIT_CONFIG", str(path))
    with pytest.raises(ValueError, match="nonsense"), TestClient(module_app):
        pass


# --- a running server and new documents (design 17) -----------------------------------------


def server_config(tmp_path: Path, sources: str) -> Path:
    path = tmp_path / "cfg.yaml"
    path.write_text(
        "chunker: { tokenizer: words, max_tokens: 80, min_tokens: 5 }\n"
        "embedder: { type: fake, model: fake, dim: 32, cache_path: null }\n"
        f"vector_store: {{ type: faiss, path: '{(tmp_path / 'indexes').as_posix()}' }}\n"
        f"retrieval: {{ sources: {sources} }}\n"
        "llm: { base_url: 'http://localhost:11434/v1', model: local, use_api_key: false }\n"
        "collection: demo\n",
        encoding="utf-8",
    )
    return path


def ingest_files(config: Path, *files: Path) -> None:
    """Another process: the command-line ingest."""
    done = CliRunner().invoke(
        cli_app, ["ingest", *map(str, files), "--collection", "demo", "--config", str(config)]
    )
    assert done.exit_code == 0, done.output


def search_docs(client: TestClient, question: str) -> set[str]:
    done = client.post("/v1/search", json={"question": question, "k": 50})
    assert done.status_code == 200, done.text
    return {hit["doc_id"] for hit in done.json()["results"]}


@pytest.mark.parametrize("sources", ["[bm25]", "[dense]", "[bm25, dense]"])
def test_a_document_ingested_while_the_server_runs_is_found_by_the_next_query(
    tmp_path: Path, sources: str
) -> None:
    path = server_config(tmp_path, sources)
    ingest_files(path, DOCS / "handbook.md")
    extra = tmp_path / "extra" / "zeppelin.md"
    extra.parent.mkdir()
    extra.write_text("# Hangar\n\nZeppelin hangar inspections happen every spring.\n", "utf-8")
    llm = FakeLLM(default="Every spring [1].")
    pipeline = RAGPipeline.from_config(load_config(path), llm=llm)
    with TestClient(create_app(config=load_config(path), pipeline=pipeline)) as client:
        wait_ready(client)
        assert "zeppelin.md" not in search_docs(client, "zeppelin hangar inspections")

        ingest_files(path, extra)  # the server keeps running
        assert "zeppelin.md" in search_docs(client, "zeppelin hangar inspections")
        asked = client.post("/v1/ask", json={"question": "zeppelin hangar inspections"})
        assert asked.status_code == 200
        assert "zeppelin hangar" in llm.calls[-1][1].content  # the new text reached the prompt


def test_a_document_removed_while_the_server_runs_is_gone_from_the_next_query(
    tmp_path: Path,
) -> None:
    path = server_config(tmp_path, "[bm25, dense]")
    ingest_files(path, DOCS / "handbook.md", DOCS / "remote-work.html")
    pipeline = RAGPipeline.from_config(load_config(path), llm=FakeLLM(default="x [1]."))
    with TestClient(create_app(config=load_config(path), pipeline=pipeline)) as client:
        wait_ready(client)
        assert "remote-work.html" in search_docs(client, "remote work approval")

        async def remove() -> None:
            from ragkit.stores.factory import build_vector_store

            config = load_config(path)
            store = build_vector_store(config, recover=True)
            await store.delete_doc(config.index_name("demo"), "remote-work.html")
            await store.save()

        asyncio.run(remove())
        assert "remote-work.html" not in search_docs(client, "remote work approval")


# --- sessions (design 11.7, 17.1) -------------------------------------------------------------


def talking(tmp_path: Path, retriever: FakeRetriever, llm: FakeLLM) -> Any:
    from ragkit.conversation.condense import LLMCondenser
    from ragkit.conversation.sessions import SQLiteSessionStore

    pipeline = build(retriever, llm)
    pipeline.sessions = SQLiteSessionStore(tmp_path / "sessions.sqlite", ttl_s=600)
    pipeline.condenser = LLMCondenser(llm, when="always")
    return create_app(config=AppConfig(), pipeline=pipeline)


def test_a_follow_up_in_a_session_is_retrieved_with_its_standalone_question(
    tmp_path: Path, retriever: FakeRetriever
) -> None:
    llm = FakeLLM(["Five days [1].", "Do interns get sick leave?", "Three days [1]."])
    with TestClient(talking(tmp_path, retriever, llm)) as client:
        wait_ready(client)
        first = client.post("/v1/ask", json={"question": "Sick leave?", "session_id": "s1"})
        second = client.post(
            "/v1/ask", json={"question": "What about interns?", "session_id": "s1"}
        )
    assert first.status_code == second.status_code == 200
    assert first.json()["session_id"] == "s1" and first.json()["standalone_question"] is None
    assert second.json()["standalone_question"] == "Do interns get sick leave?"
    assert [q.text for q in retriever.queries] == ["Sick leave?", "Do interns get sick leave?"]


def test_an_ask_without_a_session_keeps_the_original_response_shape(
    tmp_path: Path, retriever: FakeRetriever
) -> None:
    with TestClient(talking(tmp_path, retriever, FakeLLM(default="Fine [1]."))) as client:
        wait_ready(client)
        body = client.post("/v1/ask", json={"question": "Sick leave?"}).json()
    assert set(body) == {"answer", "status", "citations", "timings_ms", "usage", "trace_id"}


def test_another_users_session_is_forbidden_and_nothing_is_asked(
    tmp_path: Path, retriever: FakeRetriever
) -> None:
    llm = FakeLLM(default="Five days [1].")
    with TestClient(talking(tmp_path, retriever, llm)) as client:
        wait_ready(client)
        ask = {"question": "Sick leave?", "session_id": "s1", "user_id": "ann"}
        assert client.post("/v1/ask", json=ask).status_code == 200
        calls = len(llm.calls)
        taken = client.post("/v1/ask", json={**ask, "user_id": "bob"})
        assert taken.status_code == 403
        assert "ann" not in taken.text and len(llm.calls) == calls
        assert client.delete("/v1/sessions/s1", params={"user_id": "bob"}).status_code == 403


def test_deleting_a_session_forgets_the_conversation(
    tmp_path: Path, retriever: FakeRetriever
) -> None:
    llm = FakeLLM(["Five days [1].", "Three days [1]."])
    with TestClient(talking(tmp_path, retriever, llm)) as client:
        wait_ready(client)
        ask = {"question": "Sick leave?", "session_id": "s1"}
        client.post("/v1/ask", json=ask)
        assert client.delete("/v1/sessions/s1").status_code == 204
        client.post("/v1/ask", json={**ask, "question": "What about interns?"})
        assert client.delete("/v1/sessions/never-existed").status_code == 204
    # after the delete the second question had no history, so it was not condensed
    assert len(llm.calls) == 2 and [q.text for q in retriever.queries] == [
        "Sick leave?",
        "What about interns?",
    ]


@pytest.mark.parametrize("session_id", ["", "has space", "../etc", "a" * 65])
def test_a_bad_session_id_is_a_validation_error(client: TestClient, session_id: str) -> None:
    done = client.post("/v1/ask", json={"question": "x y", "session_id": session_id})
    assert done.status_code == 422


def test_sessions_need_a_session_store(client: TestClient) -> None:
    done = client.post("/v1/ask", json={"question": "Sick leave?", "session_id": "s1"})
    assert done.status_code == 400 and "switched off" in done.json()["detail"]
    assert client.delete("/v1/sessions/s1").status_code == 400
