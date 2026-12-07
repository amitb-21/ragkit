"""Typed configuration: YAML file plus ``RAG__SECTION__KEY`` environment overrides.

Precedence (highest first): environment variables, YAML file, built-in defaults.
Secrets (API keys, connection strings) are only accepted from the environment, are never shown
in ``repr``/dumps, and are excluded from :meth:`AppConfig.config_hash`.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import types
from pathlib import Path
from typing import Any, Literal, Union, get_args, get_origin

import yaml
from dotenv import dotenv_values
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

from ragkit.embed.presets import (
    BGE_QUERY_PREFIX,
    DEFAULT_PRESET,
    PRESETS,
    EmbedderPreset,
    check_remote_code,
    preset_for_model,
)
from ragkit.models import EmbedderFingerprint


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
    """One embedding model and everything that must match it.

    ``preset`` (a key of ``ragkit.embed.presets.PRESETS``) fills model, dim, max_seq_length and the
    prefixes; any field set next to it wins. A section that names a known ``model`` without a
    preset gets that model's settings; one with neither gets the default preset; an unknown model
    must state its ``dim`` and starts with no prefixes.
    """

    type: str = "sentence-transformers"  # sentence-transformers | fake
    model: str = "BAAI/bge-small-en-v1.5"
    dim: int = Field(default=384, gt=0)  # checked against the loaded model
    max_seq_length: int = Field(default=512, gt=0)  # checked against the loaded model
    query_prefix: str = BGE_QUERY_PREFIX
    document_prefix: str = ""
    normalize: bool = True
    trust_remote_code: bool = False  # runs code from the model repository; needs a pinned revision
    revision: str | None = None  # model repository revision; a commit hash if trust_remote_code
    batch_size: int = Field(default=64, gt=0)
    device: str = "auto"  # "cuda" when torch can see a GPU, else "cpu"; or set one explicitly
    cache_path: str | None = "data/embedding-cache.sqlite"  # None switches the cache off
    api_key: SecretStr | None = _secret()

    @property
    def fingerprint(self) -> EmbedderFingerprint:
        """What an index records about this embedder (the fake embedder derives its own)."""
        return EmbedderFingerprint(
            self.model, self.dim, self.query_prefix, self.document_prefix, self.normalize
        )

    @model_validator(mode="before")
    @classmethod
    def _expand_preset(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        values = dict(data)
        name = values.pop("preset", None)
        if name is not None:
            if name not in PRESETS:
                raise ValueError(
                    f"unknown preset {name!r}; available: {', '.join(sorted(PRESETS))}"
                )
            base: EmbedderPreset | None = PRESETS[name]
        elif "model" in values:
            base = preset_for_model(values["model"])
        else:
            base = PRESETS[DEFAULT_PRESET]
        if base is not None:
            filled: dict[str, Any] = {
                "model": base.model,
                "dim": base.dim,
                "max_seq_length": base.max_seq_length,
                "query_prefix": base.query_prefix,
                "document_prefix": base.document_prefix,
            }
        else:
            if "dim" not in values:
                raise ValueError(
                    f"embedder.dim is required for model {values['model']!r}, which has no preset"
                )
            filled = {"query_prefix": "", "document_prefix": ""}
        return {**filled, **values}

    @model_validator(mode="after")
    def _check_against_the_known_model(self) -> EmbedderConfig:
        if self.type != "sentence-transformers":
            return self
        known = preset_for_model(self.model)
        if known is not None:
            if self.dim != known.dim:
                raise ValueError(
                    f"embedder.dim ({self.dim}) does not match {self.model}, which produces "
                    f"{known.dim}-dimensional vectors"
                )
            if self.max_seq_length != known.max_seq_length:
                raise ValueError(
                    f"embedder.max_seq_length ({self.max_seq_length}) does not match "
                    f"{self.model}, whose maximum sequence length is {known.max_seq_length}"
                )
        check_remote_code(self.model, self.trust_remote_code, self.revision)
        return self


class CollectionConfig(_Section):
    """Per-collection overrides. The embedder section replaces the global one wholesale."""

    embedder: EmbedderConfig | None = None


class VectorStoreConfig(_Section):
    type: str = "faiss"  # faiss | memory | pgvector
    path: str = "data/indexes"  # where the faiss store keeps its files (git-ignored)
    dsn: SecretStr | None = _secret()
    pool_size: int = Field(8, ge=1)  # pgvector: the most connections one process opens for queries

    @model_validator(mode="after")
    def _memory_keeps_nothing_on_disk(self) -> VectorStoreConfig:
        # The default path does not count; only a path someone set (YAML or environment) does.
        if self.type == "memory" and "path" in self.model_fields_set:
            raise ValueError(
                "vector_store.path is set, but the memory store keeps nothing on disk; "
                "remove path or use type: faiss"
            )
        return self


class KeywordIndexConfig(_Section):
    type: str = "bm25"  # bm25 | postgres-fts
    analyzer: Literal["plain", "english"] = "english"  # english: stop words removed, Porter stems
    k1: float = Field(default=0.9, ge=0)  # bm25: term-frequency saturation
    b: float = Field(default=0.4, ge=0, le=1)  # bm25: length normalisation


class FusionConfig(_Section):
    type: str = "rrf"
    k: int = Field(default=60, gt=0)


class RerankerConfig(_Section):
    type: str = "none"  # none | cross-encoder | fake (tests)
    model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    batch_size: int = Field(default=32, gt=0)  # passages scored per model call
    max_length: int = Field(default=512, gt=0)  # tokens of question and passage read together
    device: str = "auto"  # auto: cuda if torch can see a GPU, else cpu
    dtype: str | None = None  # None: the model's own; "float16" halves memory (GPU only)


class RetrievalConfig(_Section):
    # which indexes are searched; both means hybrid, fused as set below
    sources: tuple[Literal["bm25", "dense"], ...] = ("bm25", "dense")
    per_source_k: int = Field(default=50, gt=0)
    fusion: FusionConfig = FusionConfig()
    candidates: int = Field(default=40, gt=0)
    query_transform: str | None = None  # None | rewrite | multi-query | hyde

    @field_validator("sources")
    @classmethod
    def _sources_are_named_once(cls, sources: tuple[str, ...]) -> tuple[str, ...]:
        if not sources or len(set(sources)) != len(sources):
            raise ValueError("sources must name bm25, dense or both, each once")
        return sources


class GenerationConfig(_Section):
    prompt: str = "answer_v1"  # a file in ragkit/generate/prompts/
    context_chunks: int = Field(default=5, gt=0)
    context_max_tokens: int = Field(default=3000, gt=0)  # counted with chunker.tokenizer
    max_chunks_per_doc: int | None = Field(default=2, gt=0)  # None: no cap per document
    max_answer_tokens: int = Field(default=500, gt=0)
    # Abstain, without asking the LLM, when the best reranker score is below this. None: never.
    # In the reranker's own score units, so it goes with the reranker (see configs/gpu.yaml).
    abstain_threshold: float | None = None


class ModelPriceConfig(_Section):
    """US dollars per million tokens."""

    input_usd_per_mtok: float = Field(ge=0)
    cached_input_usd_per_mtok: float = Field(ge=0)
    cache_write_usd_per_mtok: float = Field(ge=0)
    output_usd_per_mtok: float = Field(ge=0)


def _default_prices() -> dict[str, ModelPriceConfig]:
    # Standard tier, prompts up to 272K tokens. Read on 2026-12-05 from
    # https://developers.openai.com/api/docs/pricing and .../docs/models/gpt-6-luna
    luna = ModelPriceConfig(
        input_usd_per_mtok=0.10,
        cached_input_usd_per_mtok=0.01,
        cache_write_usd_per_mtok=0.125,
        output_usd_per_mtok=0.50,
    )
    return {"gpt-6-luna": luna}


class LLMConfig(_Section):
    type: str = "openai-compatible"
    base_url: str = "https://api.openai.com/v1"
    model: str = "gpt-6-luna"
    api_key: SecretStr | None = _secret()
    use_api_key: bool = True  # false: never send it, for example to a local server
    timeout_s: float = Field(default=120, gt=0)
    max_concurrency: int = Field(default=4, gt=0)
    max_retries: int = Field(default=4, ge=0)
    max_tokens_param: Literal["max_completion_tokens", "max_tokens"] = "max_completion_tokens"
    reasoning_effort: str | None = "none"  # null: do not send it
    prices: dict[str, ModelPriceConfig] = Field(default_factory=_default_prices)


class ConversationConfig(_Section):
    """Short-term, in-session memory (design 11.7); nothing is kept across sessions."""

    enabled: bool = True
    path: str = "data/sessions.sqlite"
    ttl_s: float = Field(default=1800, gt=0)  # a session expires this long after its last turn
    keep_turns: int = Field(default=20, gt=0)  # stored per session
    history_turns: int = Field(default=3, gt=0)  # read, and shown to the condenser
    answer_turns: int = Field(default=2, ge=0)  # of those, shown to the answer prompt
    condense_prompt: str = "condense_v1"
    condense_when: Literal["auto", "always"] = "auto"  # auto skips a message that stands alone
    condense_max_tokens: int = Field(default=100, gt=0)


class VerifierConfig(_Section):
    """Checking that the sources an answer cites support what it says (design 12.4)."""

    type: str = "none"  # none | nli | llm-judge
    policy: Literal["flag", "remove", "regenerate"] = (
        "flag"  # what to do with unsupported sentences
    )
    llm: LLMConfig | None = None  # llm-judge: its own model (a local one, say); None: the answer's
    nli_model: str = "cross-encoder/nli-deberta-v3-base"
    nli_threshold: float = Field(
        default=0.5, ge=0, le=1
    )  # entailment probability to count as supported
    nli_batch_size: int = Field(default=16, gt=0)
    nli_max_length: int = Field(default=512, gt=0)
    nli_device: str = "auto"  # auto: cuda if torch can see a GPU, else cpu


class CacheConfig(_Section):
    type: str = "memory"  # memory | redis
    url: SecretStr | None = _secret()


class JudgeConfig(_Section):
    type: str = "llm-judge"
    llm: LLMConfig = LLMConfig(base_url="http://localhost:11434/v1", model="judge-model")
    correctness_prompt: str = "judge_correctness_v1"  # eval/prompts/
    faithfulness_prompt: str = "judge_faithfulness_v1"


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
    collections: dict[str, CollectionConfig] = Field(default_factory=dict)
    vector_store: VectorStoreConfig = VectorStoreConfig()
    keyword_index: KeywordIndexConfig = KeywordIndexConfig()
    retrieval: RetrievalConfig = RetrievalConfig()
    reranker: RerankerConfig = RerankerConfig()
    generation: GenerationConfig = GenerationConfig()
    llm: LLMConfig = LLMConfig()
    verifier: VerifierConfig = VerifierConfig()
    conversation: ConversationConfig = ConversationConfig()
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

    def embedder_for(self, collection: str | None) -> EmbedderConfig:
        """The collection's own embedder if it overrides one, else the global embedder."""
        override = self.collections.get(collection) if collection is not None else None
        return override.embedder if override is not None and override.embedder else self.embedder

    def index_name(self, collection: str | None = None) -> str:
        """``collection@index_version``, the name of the index in the stores."""
        return f"{collection or self.collection}@{self.index_version}"

    @model_validator(mode="after")
    def _chunks_fit_the_embedder(self) -> AppConfig:
        embedders = [("", self.embedder)] + [
            (f"collections.{name}.embedder: ", coll.embedder)
            for name, coll in self.collections.items()
            if coll.embedder is not None
        ]
        keep = self.chunker.keep_together_max_tokens
        for where, embedder in embedders:
            limit = embedder.max_seq_length
            room = limit - HEADER_ALLOWANCE_TOKENS
            if self.chunker.max_tokens > room:
                raise ValueError(
                    f"{where}chunker.max_tokens ({self.chunker.max_tokens}) + "
                    f"{HEADER_ALLOWANCE_TOKENS} exceeds the embedder's max sequence length "
                    f"({limit}, set by embedder.max_seq_length for {embedder.model}); longer "
                    "input is silently truncated, so a chunk's embedding would cover only its start"
                )
            if keep is not None and keep > room:
                raise ValueError(
                    f"{where}chunker.keep_together_max_tokens ({keep}) + "
                    f"{HEADER_ALLOWANCE_TOKENS} exceeds the embedder's max sequence length "
                    f"({limit})"
                )
        if keep is not None and keep < self.chunker.max_tokens:
            raise ValueError(
                f"chunker.keep_together_max_tokens ({keep}) must be at least "
                f"chunker.max_tokens ({self.chunker.max_tokens})"
            )
        return self

    def chunker_spec(self, collection: str | None = None) -> dict[str, Any]:
        """The chunker settings as a registry spec, with the keep-together cap resolved from the
        collection's embedder (the global one if the collection does not override it)."""
        spec: dict[str, Any] = self.chunker.model_dump()
        if spec["keep_together_max_tokens"] is None:
            limit = self.embedder_for(collection).max_seq_length
            spec["keep_together_max_tokens"] = limit - HEADER_ALLOWANCE_TOKENS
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


def _model_in(annotation: Any) -> tuple[type[BaseModel] | None, bool]:
    """The pydantic model inside an annotation (through ``X | None`` and ``dict[str, X]``), and
    whether it is the value type of a dict."""
    origin = get_origin(annotation)
    if origin is Union or origin is types.UnionType:
        for arg in get_args(annotation):
            model, in_dict = _model_in(arg)
            if model is not None:
                return model, in_dict
    elif origin is dict:
        args = get_args(annotation)
        if len(args) == 2:
            model, _ = _model_in(args[1])
            if model is not None:
                return model, True
    elif isinstance(annotation, type) and issubclass(annotation, BaseModel):
        return annotation, False
    return None, False


def _secret_paths(model: type[BaseModel], prefix: tuple[str, ...] = ()) -> set[tuple[str, ...]]:
    """Dotted paths of every secret field; ``*`` stands for a key of a dict of sections."""
    paths: set[tuple[str, ...]] = set()
    for name, field in model.model_fields.items():
        annotation = field.annotation
        if _is_secret_annotation(annotation):
            paths.add((*prefix, name))
            continue
        nested, in_dict = _model_in(annotation)
        if nested is not None:
            where = (*prefix, name, "*") if in_dict else (*prefix, name)
            paths |= _secret_paths(nested, where)
    return paths


def _matches(data: Any, path: tuple[str, ...], seen: tuple[str, ...] = ()) -> list[tuple[str, ...]]:
    """Concrete paths in ``data`` that match ``path`` (where ``*`` matches any dict key)."""
    if not path:
        return [seen]
    if not isinstance(data, dict):
        return []
    head, rest = path[0], path[1:]
    if head == "*":
        return [m for key, value in data.items() for m in _matches(value, rest, (*seen, str(key)))]
    if head in data:
        return _matches(data[head], rest, (*seen, head))
    return []


def _format_validation_error(source: str, error: ValidationError) -> ConfigError:
    lines = [f"Invalid configuration ({source}):"]
    for item in error.errors():
        where = ".".join(str(part) for part in item["loc"]) or "<root>"
        if item["type"] == "extra_forbidden":
            lines.append(f"  - {where}: unknown key")
        else:
            lines.append(f"  - {where}: {str(item['msg']).removeprefix('Value error, ')}")
    return ConfigError("\n".join(lines))


def _merge(base: dict[str, Any], change: dict[str, Any]) -> dict[str, Any]:
    """``change`` on top of ``base``: mappings are merged key by key, everything else replaced."""
    merged = dict(base)
    for key, value in change.items():
        old = merged.get(key)
        both = isinstance(old, dict) and isinstance(value, dict)
        merged[key] = _merge(old, value) if both else value  # type: ignore[arg-type]
    return merged


def _read_file(file: Path, children: tuple[Path, ...] = ()) -> dict[str, Any]:
    """The mapping in a YAML file, on top of the file it ``extends`` (a path relative to it)."""
    if not file.is_file():
        raise ConfigError(f"Configuration file not found: {file}")
    if file.resolve() in children:
        raise ConfigError(f"Configuration file {file} extends itself, directly or indirectly")
    try:
        data = yaml.safe_load(file.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ConfigError(f"Invalid YAML in {file}: {exc}") from exc
    if data is None:
        data = {}
    if not isinstance(data, dict):
        raise ConfigError(f"Configuration file {file} must contain a mapping at the top level")
    for secret in sorted(_secret_paths(AppConfig)):
        for found in _matches(data, secret):
            dotted = ".".join(found)
            variable = "RAG__" + "__".join(part.upper().replace("-", "_") for part in found)
            raise ConfigError(
                f"Secret '{dotted}' must come from the environment ({variable}), not from {file}"
            )
    if "extends" not in data:
        return data
    parent = data.pop("extends")
    if not isinstance(parent, str):
        raise ConfigError(f"extends in {file} must be the path of another configuration file")
    return _merge(_read_file(file.parent / parent, (*children, file.resolve())), data)


def _read_env_file(file: Path) -> dict[str, Any]:
    """The ``RAG__`` entries of a ``.env`` file as nested settings. Empty entries and entries the
    environment already sets are left out; other names are not ours."""
    if not file.is_file():
        return {}
    present = {name.upper() for name in os.environ}
    data: dict[str, Any] = {}
    for name, value in dotenv_values(file, encoding="utf-8").items():
        if not name.upper().startswith("RAG__") or not value or name.upper() in present:
            continue
        *parents, leaf = name.lower().split("__")[1:]
        node = data
        for part in parents:
            node = node.setdefault(part, {})
        node[leaf] = value
    return data


def load_config(path: str | Path | None = None, *, env_file: str | Path | None = None) -> AppConfig:
    """Load configuration from ``path`` (YAML) with environment overrides applied.

    A file may name another in ``extends`` and state only what differs from it. With no path, only
    defaults and environment variables are used. ``env_file`` adds the ``RAG__`` entries of a
    ``.env`` file: the environment beats it, and it beats the YAML. All problems are reported in
    one :class:`ConfigError`.
    """
    data: dict[str, Any] = {}
    source = "defaults"
    if path is not None:
        source = str(Path(path))
        data = _read_file(Path(path))
    if env_file is not None:
        data = _merge(data, _read_env_file(Path(env_file)))
    try:
        return AppConfig(**data)
    except ValidationError as exc:
        raise _format_validation_error(source, exc) from exc


def load_runtime_config(path: str | Path | None = None) -> AppConfig:
    """The configuration of a running command or service: the YAML at ``path``, the ``RAG__``
    entries of ``.env`` in the working directory (or of the file ``RAGKIT_ENV_FILE`` names; empty
    for none) and the environment."""
    env_file = os.environ.get("RAGKIT_ENV_FILE", ".env")
    return load_config(path, env_file=env_file or None)
