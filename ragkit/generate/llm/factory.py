"""Build the LLM client from configuration."""

from __future__ import annotations

from ragkit import registry
from ragkit.config import LLMConfig
from ragkit.generate.llm import fake as _fake  # noqa: F401  (registers "fake")
from ragkit.generate.llm import openai_compat as _openai  # noqa: F401  (registers the HTTP client)
from ragkit.generate.llm.base import ModelPrice
from ragkit.ports import LLMClient


def build_llm(config: LLMConfig) -> LLMClient:
    """The client of an ``llm`` section. As for embedders, settings the adapter does not take
    are left out."""
    spec = config.model_dump(exclude={"use_api_key", "prices"})
    spec["api_key"] = config.api_key if config.use_api_key else None
    spec["prices"] = {
        model: ModelPrice(
            price.input_usd_per_mtok,
            price.cached_input_usd_per_mtok,
            price.cache_write_usd_per_mtok,
            price.output_usd_per_mtok,
        )
        for model, price in config.prices.items()
    }
    accepted = registry.accepted_params("llm", config.type)
    params = {k: v for k, v in spec.items() if k == "type" or accepted is None or k in accepted}
    client: LLMClient = registry.create("llm", params)
    return client
