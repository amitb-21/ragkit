"""Known embedding models: their settings and what is needed to load them safely."""

from __future__ import annotations

import re
from dataclasses import dataclass

BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
COMMIT_HASH = re.compile(r"^[0-9a-f]{40}$")
DEFAULT_PRESET = "bge-small-en-v1.5"


@dataclass(frozen=True)
class EmbedderPreset:
    model: str
    dim: int  # checked against the loaded model
    max_seq_length: int  # longer input is silently truncated by the model
    query_prefix: str = ""
    document_prefix: str = ""
    requires_remote_code: bool = False  # the model repository ships custom code


PRESETS: dict[str, EmbedderPreset] = {
    "bge-small-en-v1.5": EmbedderPreset(
        "BAAI/bge-small-en-v1.5", 384, 512, query_prefix=BGE_QUERY_PREFIX
    ),
    "bge-base-en-v1.5": EmbedderPreset(
        "BAAI/bge-base-en-v1.5", 768, 512, query_prefix=BGE_QUERY_PREFIX
    ),
    "e5-small-v2": EmbedderPreset(
        "intfloat/e5-small-v2", 384, 512, query_prefix="query: ", document_prefix="passage: "
    ),
    "e5-base-v2": EmbedderPreset(
        "intfloat/e5-base-v2", 768, 512, query_prefix="query: ", document_prefix="passage: "
    ),
    # nomic ships custom modelling code, so it never turns trust_remote_code on by itself.
    "nomic-embed-text-v1.5": EmbedderPreset(
        "nomic-ai/nomic-embed-text-v1.5",
        768,
        8192,
        query_prefix="search_query: ",
        document_prefix="search_document: ",
        requires_remote_code=True,
    ),
}


def preset_for_model(model: str) -> EmbedderPreset | None:
    """The preset whose model ID is ``model``, if any."""
    return next((p for p in PRESETS.values() if p.model == model), None)


def check_remote_code(model: str, trust_remote_code: bool, revision: str | None) -> None:
    """Remote code must be switched on explicitly, and only for a pinned commit."""
    known = preset_for_model(model)
    if known is not None and known.requires_remote_code and not trust_remote_code:
        raise ValueError(
            f"{model} runs custom code from its model repository; to use it set "
            "embedder.trust_remote_code: true and pin embedder.revision to the repository's "
            "commit hash (40 hex characters)"
        )
    if not trust_remote_code:
        return
    if revision is None:
        raise ValueError(
            f"embedder.trust_remote_code is on for {model}, so embedder.revision must pin the "
            "model repository to a commit hash (40 hex characters)"
        )
    if not COMMIT_HASH.match(revision):
        raise ValueError(
            "embedder.revision must be a full 40-character commit hash when trust_remote_code "
            f"is on, got {revision!r}"
        )
