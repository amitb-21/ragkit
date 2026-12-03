"""Build the vector store from configuration."""

from __future__ import annotations

from ragkit import registry
from ragkit.config import AppConfig
from ragkit.ports import VectorStore
from ragkit.stores.index_meta import IndexMetaStore
from ragkit.stores.vector import memory_store as _memory  # noqa: F401  (registers "memory")


def build_vector_store(config: AppConfig, *, meta: IndexMetaStore | None = None) -> VectorStore:
    """The configured vector store. Settings the chosen adapter does not take are left out (the
    memory store, for example, ignores ``path``: it only persists if given a ``directory``)."""
    section = config.vector_store
    try:
        from ragkit.stores.vector import faiss_store as _faiss  # noqa: F401  (registers "faiss")
    except ImportError as error:
        if section.type == "faiss":
            raise ValueError(
                "the faiss vector store needs the 'faiss' extra: uv sync --all-extras"
            ) from error
    spec = section.model_dump()  # secrets (dsn) are excluded from dumps
    accepted = registry.accepted_params("vector_store", section.type)
    params = {
        key: value
        for key, value in spec.items()
        if key == "type" or accepted is None or key in accepted
    }
    if meta is not None and (accepted is None or "meta" in accepted):
        params["meta"] = meta
    store: VectorStore = registry.create("vector_store", params)
    return store
