"""Typed configuration: YAML file plus ``RAG__SECTION__KEY`` environment overrides.

Precedence (highest first): environment variables, YAML file, built-in defaults.
Secrets (API keys, connection strings) are only accepted from the environment, are never shown
in ``repr``/dumps, and are excluded from :meth:`AppConfig.config_hash`.
"""

from __future__ import annotations

import hashlib
import json
import re
import types
from pathlib import Path
from typing import Any, Literal, Union, get_args, get_origin

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    SecretStr,
    ValidationError,
    field_validator,
    model_validator,
)
from pydantic_settings import BaseSettings, PydanticBaseSettingsSource, SettingsConfigDict


class ConfigError(ValueError):
    """The configuration is missing, malformed or invalid."""


class _Section(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


def _secret() -> Any:
    """A secret field: environment only, hidden from dumps and from the config hash."""
    return Field(default=None, exclude=True)


class LoaderConfig(_Section):
    type: str


# Room left for the "title > heading path" header that is embedded together with a chunk.
HEADER_ALLOWANCE_TOKENS = 64


class ChunkerConfig(_Section):
    type: str = "structure-aware"  # structure-aware | fixed
    tokenizer: str = "BAAI/bge-small-en-v1.5"  # counts chunk sizes; "words" works offline
    max_tokens: int = Field(default=400, gt=0)
    min_tokens: int = Field(default=100, ge=0)
    merge_small: Literal["siblings", "any"] = "siblings"  # how sections under min_tokens merge
    overlap: Literal["none", "last_block"] = "last_block"
    overlap_tokens: int = Field(default=60, ge=0)  # overlap budget (fixed: window overlap)
    keep_together: list[str] = Field(default_factory=list)  # regexes that start a unit
    keep_together_max_tokens: int | None = Field(default=None, gt=0)  # None: embedder max - 64

    @field_validator("keep_together")
    @classmethod
    def _patterns_compile(cls, patterns: list[str]) -> list[str]:
        for pattern in patterns:
            try:
                re.compile(pattern)
            except re.error as exc:
                raise ValueError(f"invalid regular expression {pattern!r}: {exc}") from exc
        return patterns

    @model_validator(mode="after")
    def _sizes_are_consistent(self) -> ChunkerConfig:
        if self.min_tokens > self.max_tokens:
            raise ValueError(
                f"min_tokens ({self.min_tokens}) must not exceed max_tokens ({self.max_tokens})"
            )
        if self.overlap_tokens >= self.max_tokens:
            raise ValueError(
                f"overlap_tokens ({self.overlap_tokens}) must be smaller than "
                f"max_tokens ({self.max_tokens})"
            )
        return self


class EmbedderConfig(_Section):
    type: str = "sentence-transformers"
    model: str = "BAAI/bge-small-en-v1.5"
    batch_size: int = Field(default=64, gt=0)
    device: str = "cpu"
    max_seq_length: int = Field(default=512, gt=0)  # longer input is silently truncated
    api_key: SecretStr | None = _secret()


class VectorStoreConfig(_Section):
    type: str = "faiss"
    dsn: SecretStr | None = _secret()


class KeywordIndexConfig(_Section):
    type: str = "bm25"


class FusionConfig(_Section):
    type: str = "rrf"
    k: int = Field(default=60, gt=0)


class RerankerConfig(_Section):
    type: str = "cross-encoder"
    model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"


class RetrievalConfig(_Section):
    per_source_k: int = Field(default=50, gt=0)
    fusion: FusionConfig = FusionConfig()
    candidates: int = Field(default=40, gt=0)
    query_transform: str | None = None  # None | rewrite | multi-query | hyde


class GenerationConfig(_Section):
    context_chunks: int = Field(default=5, gt=0)
    max_answer_tokens: int = Field(default=500, gt=0)
    abstain_threshold: float = 0.15  # calibrated on the dev set


class LLMConfig(_Section):
    type: str = "openai-compatible"
    base_url: str = "http://localhost:11434/v1"
    model: str = "llama3.1:8b"
    api_key: SecretStr | None = _secret()
    timeout_s: float = Field(default=60, gt=0)


class VerifierConfig(_Section):
    type: str = "none"  # none | nli | llm-judge


class CacheConfig(_Section):
    type: str = "memory"  # memory | redis
    url: SecretStr | None = _secret()


class JudgeConfig(_Section):
    type: str = "llm-judge"
    llm: LLMConfig = LLMConfig(model="judge-model")


class EvalConfig(_Section):
    splits_dir: str = "eval/splits"
    split: Literal["dev", "test", "all"] = "dev"
    judge: JudgeConfig = JudgeConfig()


def _default_loaders() -> list[LoaderConfig]:
    return [LoaderConfig(type="markdown"), LoaderConfig(type="html"), LoaderConfig(type="pdf")]


class AppConfig(BaseSettings):
    """The whole pipeline configuration. Experiments are configs, not code branches."""

    model_config = SettingsConfigDict(
        env_prefix="RAG__",
        env_nested_delimiter="__",
        extra="forbid",
        frozen=True,
    )

    collection: str = "docs"  # bump index_version when the embedder or chunker changes
    index_version: str = "v1"
    loaders: list[LoaderConfig] = Field(default_factory=_default_loaders)
    chunker: ChunkerConfig = ChunkerConfig()
    embedder: EmbedderConfig = EmbedderConfig()
    vector_store: VectorStoreConfig = VectorStoreConfig()
    keyword_index: KeywordIndexConfig = KeywordIndexConfig()
    retrieval: RetrievalConfig = RetrievalConfig()
    reranker: RerankerConfig = RerankerConfig()
    generation: GenerationConfig = GenerationConfig()
    llm: LLMConfig = LLMConfig()
    verifier: VerifierConfig = VerifierConfig()
    cache: CacheConfig = CacheConfig()
    eval: EvalConfig = EvalConfig()

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        # Environment wins over the YAML values passed in as init arguments.
        return (env_settings, init_settings)

    @model_validator(mode="after")
    def _chunks_fit_the_embedder(self) -> AppConfig:
        limit = self.embedder.max_seq_length
        model = self.embedder.model
        room = limit - HEADER_ALLOWANCE_TOKENS
        if self.chunker.max_tokens > room:
            raise ValueError(
                f"chunker.max_tokens ({self.chunker.max_tokens}) + {HEADER_ALLOWANCE_TOKENS} "
                f"exceeds the embedder's max sequence length ({limit}, set by "
                f"embedder.max_seq_length for {model}); longer input is silently truncated, so "
                f"a chunk's embedding would cover only its start"
            )
        keep = self.chunker.keep_together_max_tokens
        if keep is not None:
            if keep > room:
                raise ValueError(
                    f"chunker.keep_together_max_tokens ({keep}) + {HEADER_ALLOWANCE_TOKENS} "
                    f"exceeds the embedder's max sequence length ({limit})"
                )
            if keep < self.chunker.max_tokens:
                raise ValueError(
                    f"chunker.keep_together_max_tokens ({keep}) must be at least "
                    f"chunker.max_tokens ({self.chunker.max_tokens})"
                )
        return self

    def chunker_spec(self) -> dict[str, Any]:
        """The chunker settings as a registry spec, with the keep-together cap resolved."""
        spec: dict[str, Any] = self.chunker.model_dump()
        if spec["keep_together_max_tokens"] is None:
            spec["keep_together_max_tokens"] = (
                self.embedder.max_seq_length - HEADER_ALLOWANCE_TOKENS
            )
        return spec

    def config_hash(self) -> str:
        """SHA-256 of the canonical JSON of all non-secret values (secrets are excluded)."""
        canonical = json.dumps(
            self.model_dump(mode="json"), sort_keys=True, separators=(",", ":"), ensure_ascii=True
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _is_secret_annotation(annotation: Any) -> bool:
    if annotation is SecretStr:
        return True
    origin = get_origin(annotation)
    if origin is Union or origin is types.UnionType:
        return any(_is_secret_annotation(arg) for arg in get_args(annotation))
    return False


def _secret_paths(model: type[BaseModel], prefix: tuple[str, ...] = ()) -> set[tuple[str, ...]]:
    paths: set[tuple[str, ...]] = set()
    for name, field in model.model_fields.items():
        annotation = field.annotation
        if _is_secret_annotation(annotation):
            paths.add((*prefix, name))
        elif isinstance(annotation, type) and issubclass(annotation, BaseModel):
            paths |= _secret_paths(annotation, (*prefix, name))
    return paths


def _has_path(data: Any, path: tuple[str, ...]) -> bool:
    for key in path:
        if not isinstance(data, dict) or key not in data:
            return False
        data = data[key]
    return True


def _format_validation_error(source: str, error: ValidationError) -> ConfigError:
    lines = [f"Invalid configuration ({source}):"]
    for item in error.errors():
        where = ".".join(str(part) for part in item["loc"]) or "<root>"
        if item["type"] == "extra_forbidden":
            lines.append(f"  - {where}: unknown key")
        else:
            lines.append(f"  - {where}: {item['msg']}")
    return ConfigError("\n".join(lines))


def load_config(path: str | Path | None = None) -> AppConfig:
    """Load configuration from ``path`` (YAML) with environment overrides applied.

    With no path, only defaults and environment variables are used. All problems are reported in
    one :class:`ConfigError`.
    """
    data: Any = {}
    source = "defaults"
    if path is not None:
        file = Path(path)
        source = str(file)
        if not file.is_file():
            raise ConfigError(f"Configuration file not found: {file}")
        try:
            data = yaml.safe_load(file.read_text(encoding="utf-8"))
        except yaml.YAMLError as exc:
            raise ConfigError(f"Invalid YAML in {file}: {exc}") from exc
        if data is None:
            data = {}
        if not isinstance(data, dict):
            raise ConfigError(f"Configuration file {file} must contain a mapping at the top level")
        for secret in sorted(_secret_paths(AppConfig)):
            if _has_path(data, secret):
                dotted = ".".join(secret)
                raise ConfigError(
                    f"Secret '{dotted}' must come from the environment "
                    f"(RAG__{'__'.join(part.upper() for part in secret)}), not from {file}"
                )
    try:
        return AppConfig(**data)
    except ValidationError as exc:
        raise _format_validation_error(source, exc) from exc
