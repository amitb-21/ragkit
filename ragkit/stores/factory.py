"""Build the vector store from configuration."""

from __future__ import annotations

from ragkit import registry
from ragkit.config import AppConfig
from ragkit.ports import VectorStore
from ragkit.stores.index_meta import IndexMetaStore
from ragkit.stores.vector import memory_store as _memory  # noqa: F401  (registers "memory")


def build_vector_store(config: AppConfig, *, meta: IndexMetaStore | None = None) -> VectorStore:
    """The configured vector store.

    A setting that someone set explicitly but the chosen adapter does not take is an error, never
    silently ignored (for example ``path`` with the memory store). Defaults the adapter does not
    use are simply not passed.
    """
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
    if accepted is not None:
        unsupported = sorted(section.model_fields_set - {"type"} - accepted)
        if unsupported:
            names = ", ".join(f"vector_store.{name}" for name in unsupported)
            raise ValueError(
                f"{names} is set, but the {section.type!r} store does not take it; remove it "
                "from the configuration"
            )
    params = {
        key: value
        for key, value in spec.items()
        if key == "type" or accepted is None or key in accepted
    }
    if meta is not None and (accepted is None or "meta" in accepted):
        params["meta"] = meta
    store: VectorStore = registry.create("vector_store", params)
    return store
