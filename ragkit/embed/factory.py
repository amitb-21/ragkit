"""Build the embedder for a collection from configuration."""

from __future__ import annotations

from ragkit import registry
from ragkit.config import AppConfig
from ragkit.embed import fake as _fake  # noqa: F401  (registers "fake")
from ragkit.embed import sentence_transformers as _st  # noqa: F401  (registers the real embedder)
from ragkit.embed.cache import CachedEmbedder, EmbeddingCache
from ragkit.ports import Embedder


def build_embedder(
    config: AppConfig, collection: str | None = None, *, cache: EmbeddingCache | None = None
) -> Embedder:
    """The collection's embedder (its override, else the global one), cached if configured.

    The embedder section is passed to the registry factory by name; settings the chosen adapter
    does not take (for example the model name for ``fake``) are left out.
    """
    section = config.embedder_for(collection)
    spec = section.model_dump()  # secrets are excluded from dumps
    cache_path = spec.pop("cache_path")
    accepted = registry.accepted_params("embedder", section.type)
    params = {
        key: value
        for key, value in spec.items()
        if key == "type" or accepted is None or key in accepted
    }
    embedder: Embedder = registry.create("embedder", params)
    if cache is None and cache_path is None:
        return embedder
    return CachedEmbedder(embedder, cache if cache is not None else EmbeddingCache(cache_path))
