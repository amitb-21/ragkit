"""Shutting the pipeline down closes the connections its parts hold (step 5.2)."""

from __future__ import annotations

from ragkit.config import AppConfig
from ragkit.generate.llm.fake import FakeLLM
from ragkit.pipeline import RAGPipeline
from ragkit.stores.vector.memory_store import MemoryVectorStore


class _Pooled(MemoryVectorStore):
    closed = 0

    def close(self) -> None:
        self.closed += 1


async def test_closing_the_pipeline_closes_the_vector_store() -> None:
    config = AppConfig(
        vector_store={"type": "memory"},
        chunker={"tokenizer": "words"},
        conversation={"enabled": False},
    )
    built = RAGPipeline.from_config(config, llm=FakeLLM([]))
    store = _Pooled()
    built.retriever._store = store  # type: ignore[attr-defined]
    await built.aclose()
    assert store.closed == 1
