"""``ragkit chat``: a terminal conversation over a collection (design 11.7)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import httpx
import respx
from typer.testing import CliRunner

from ragkit.cli import app

ROOT = Path(__file__).resolve().parents[2]
DOCS = ROOT / "tests" / "fixtures" / "docs"
URL = "http://localhost:11434/v1/chat/completions"


def reply(text: str) -> httpx.Response:
    body = {
        "model": "local",
        "choices": [{"message": {"content": text}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 100, "completion_tokens": 5},
    }
    return httpx.Response(200, json=body)


def write_config(tmp_path: Path) -> Path:
    path = tmp_path / "cfg.yaml"
    path.write_text(
        "chunker: { tokenizer: words, max_tokens: 80, min_tokens: 20 }\n"
        "embedder: { type: fake, model: fake, dim: 32, cache_path: null }\n"
        f"vector_store: {{ type: faiss, path: '{(tmp_path / 'indexes').as_posix()}' }}\n"
        "llm: { base_url: 'http://localhost:11434/v1', model: local, use_api_key: false }\n"
        f"conversation: {{ path: '{(tmp_path / 'sessions.sqlite').as_posix()}', "
        "condense_when: always }\n",
        encoding="utf-8",
    )
    done = CliRunner().invoke(
        app,
        ["ingest", str(DOCS / "handbook.md"), "--collection", "demo", "--config", str(path)],
    )
    assert done.exit_code == 0, done.output
    return path


def chat(config: Path, text: str, *flags: str) -> Any:
    return CliRunner().invoke(
        app, ["chat", "--collection", "demo", "--config", str(config), *flags], input=text
    )


def test_a_follow_up_shows_the_rewritten_question_in_the_trace(tmp_path: Path) -> None:
    config = write_config(tmp_path)
    with respx.mock as router:
        route = router.post(URL).mock(
            side_effect=[
                reply("Within 3 days of returning [1]."),  # turn 1
                reply("When is the medical certificate due for sick leave?"),  # the rewrite
                reply("The same, within 3 days [1]."),  # turn 2
            ]
        )
        done = chat(config, "sick leave certificate\nand when is it due?\n/exit\n")
    assert done.exit_code == 0, done.output
    assert route.call_count == 3  # the first question was not condensed
    assert done.output.count("Within 3 days of returning [1].") == 1
    assert "rewritten: When is the medical certificate due for sick leave?" in done.output
    assert done.output.count("rewritten:") == 1  # only the follow-up
    assert "session:" in done.output


def test_a_session_can_be_continued_in_a_later_chat(tmp_path: Path) -> None:
    config = write_config(tmp_path)
    with respx.mock as router:
        router.post(URL).mock(side_effect=[reply("Three days [1].")])
        chat(config, "sick leave certificate\n", "--session", "mine")
    with respx.mock as router:
        route = router.post(URL).mock(
            side_effect=[reply("Sick leave certificate due?"), reply("Ok [1].")]
        )
        done = chat(config, "and is it paid?\n", "--session", "mine")
    assert done.exit_code == 0, done.output
    assert route.call_count == 2 and "rewritten: Sick leave certificate due?" in done.output


def test_end_of_input_and_blank_lines_end_the_chat_quietly(tmp_path: Path) -> None:
    config = write_config(tmp_path)
    with respx.mock as router:
        route = router.post(URL).mock(return_value=reply("x [1]."))
        done = chat(config, "\n   \n")
    assert done.exit_code == 0 and route.call_count == 0


def test_a_failed_request_is_reported_and_the_chat_goes_on(tmp_path: Path) -> None:
    config = write_config(tmp_path)
    with respx.mock as router:
        router.post(URL).mock(
            side_effect=[httpx.Response(400, json={"error": {"message": "bad"}}), reply("ok [1].")]
        )
        done = chat(config, "sick leave certificate\nsick leave certificate\n/exit\n")
    assert done.exit_code == 0, done.output
    assert "error:" in done.output and "ok [1]." in done.output


def test_a_collection_that_was_never_ingested_is_said_so(tmp_path: Path) -> None:
    config = write_config(tmp_path)
    done = CliRunner().invoke(
        app, ["chat", "--collection", "empty", "--config", str(config)], input="hello there\n"
    )
    assert done.exit_code == 0 and "has it been ingested" in done.output
