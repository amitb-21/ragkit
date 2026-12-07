"""Build the vector store and the keyword index from configuration."""

from __future__ import annotations

from contextlib import AbstractContextManager, nullcontext
from pathlib import Path
from typing import Any

from ragkit import registry
from ragkit.config import AppConfig, VectorStoreConfig
from ragkit.ingest.manifest import MemoryManifest, PgManifest, SqliteManifest
from ragkit.ports import KeywordIndex, Manifest, VectorStore
from ragkit.stores.index_meta import IndexMetaStore
from ragkit.stores.keyword import bm25 as _bm25  # noqa: F401  (registers "bm25")
from ragkit.stores.lock import pg_writer_lock, writer_lock
from ragkit.stores.vector import memory_store as _memory  # noqa: F401  (registers "memory")


def _create(kind: str, section: Any, **extra: Any) -> Any:
    """Create ``kind`` from its config section.

    A setting that someone set explicitly but the chosen adapter does not take is an error, never
    silently ignored (for example ``path`` with the memory store). Defaults the adapter does not
    use are simply not passed.
    """
    accepted = registry.accepted_params(kind, section.type)
    if accepted is not None:
        unsupported = sorted(section.model_fields_set - {"type"} - accepted)
        if unsupported:
            names = ", ".join(f"{kind}.{name}" for name in unsupported)
            raise ValueError(
                f"{names} is set, but the {section.type!r} {kind.replace('_', ' ')} does not "
                "take it; remove it from the configuration"
            )
    spec = section.model_dump()  # secrets (such as a dsn) are excluded from dumps
    params = {
        key: value
        for key, value in spec.items()
        if key == "type" or accepted is None or key in accepted
    }
    params.update({k: v for k, v in extra.items() if accepted is None or k in accepted})
    return registry.create(kind, params)


def build_vector_store(
    config: AppConfig, *, meta: IndexMetaStore | None = None, recover: bool = False
) -> VectorStore:
    """The configured vector store (see ``_create`` for how settings are handled).

    ``recover`` is for the one process that writes: it lets a file-backed store drop what a crashed
    ingest left behind. Stores with transactions have nothing to recover and ignore it.
    """
    section = config.vector_store
    try:
        from ragkit.stores.vector import faiss_store as _faiss  # noqa: F401  (registers "faiss")
    except ImportError as error:
        if section.type == "faiss":
            raise ValueError(
                "the faiss vector store needs the 'faiss' extra: "
                "uv sync --all-extras --no-extra cuda"
            ) from error
    extra: dict[str, Any] = {"recover": True} if recover else {}
    if section.type == "pgvector":
        extra["dsn"] = _dsn(config)  # a secret: not part of the dumped section
        try:
            from ragkit.stores.vector import pgvector_store as _pg  # noqa: F401  (registers it)
        except ImportError as error:
            raise ValueError(
                "the pgvector store needs the 'pgvector' extra: "
                "uv sync --all-extras --no-extra cuda"
            ) from error
    if meta is not None:
        extra["meta"] = meta
    if section.type != "pgvector" and "dsn" in section.model_fields_set:
        # a secret kept in .env for the database store: other stores simply do not get it
        section = section.model_copy()
        section.model_fields_set.discard("dsn")
    if section.type == "pgvector" and section.path == VectorStoreConfig().path:
        # base.yaml names the default directory; a database keeps nothing there
        section = section.model_copy()
        section.model_fields_set.discard("path")
        section.model_fields_set.discard("dsn")  # passed above
    store: VectorStore = _create("vector_store", section, **extra)
    return store


def _dsn(config: AppConfig) -> str:
    dsn = config.vector_store.dsn
    if dsn is None:
        raise ValueError(
            "the pgvector store needs a connection string: set RAG__VECTOR_STORE__DSN, for "
            "example in .env"
        )
    return dsn.get_secret_value()


def build_manifest(config: AppConfig) -> Manifest:
    """The manifest beside the configured vector store."""
    if config.vector_store.type == "pgvector":
        return PgManifest(_dsn(config))
    if config.vector_store.type == "memory":
        return MemoryManifest()
    return SqliteManifest(Path(config.vector_store.path) / "manifest.sqlite")


def ingest_lock(config: AppConfig) -> AbstractContextManager[None]:
    """Held by an ingest from before it opens the vector store until it is done: one writer at a
    time, for the FAISS files and for a PostgreSQL database."""
    if config.vector_store.type == "pgvector":
        return pg_writer_lock(_dsn(config))
    if config.vector_store.type == "faiss":
        return writer_lock(config.vector_store.path)
    return nullcontext()


def build_keyword_index(config: AppConfig) -> KeywordIndex:
    """The configured keyword index."""
    index: KeywordIndex = _create("keyword_index", config.keyword_index)
    return index
