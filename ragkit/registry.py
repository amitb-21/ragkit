"""Component registry and entry-point plugins (design section 6.3).

Adapters register a factory under ``(kind, name)``; configuration selects one with
``type: name``. Installed packages can add components by declaring an entry point in the
``ragkit.plugins`` group; importing it runs its ``@register`` decorators.
"""

from __future__ import annotations

import inspect
from collections.abc import Callable, Mapping
from importlib.metadata import entry_points
from typing import Any

_REGISTRY: dict[tuple[str, str], Callable[..., Any]] = {}

type Factory = Callable[..., Any]


def register(kind: str, name: str) -> Callable[[Factory], Factory]:
    """Class or function decorator: make ``name`` available as a component of ``kind``."""

    def deco(factory: Factory) -> Factory:
        key = (kind, name)
        if key in _REGISTRY:
            raise ValueError(f"duplicate component {kind}/{name}")
        _REGISTRY[key] = factory
        return factory

    return deco


def available(kind: str) -> list[str]:
    """Sorted names registered for ``kind``."""
    return sorted(name for (k, name) in _REGISTRY if k == kind)


def accepted_params(kind: str, name: str) -> set[str] | None:
    """Keyword names the factory accepts, or ``None`` if it takes ``**kwargs``."""
    try:
        factory = _REGISTRY[(kind, name)]
    except KeyError:
        names = available(kind)
        listing = ", ".join(names) if names else "none registered"
        raise ValueError(f"unknown {kind}: {name!r} (available: {listing})") from None
    parameters = inspect.signature(factory).parameters.values()
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in parameters):
        return None
    return {p.name for p in parameters}


def create(kind: str, spec: Mapping[str, Any]) -> Any:
    """Build a component from a config spec such as ``{"type": "bm25", "k1": 0.9}``."""
    params = dict(spec)
    try:
        name = params.pop("type")
    except KeyError:
        raise ValueError(f"{kind} spec needs a 'type' key, got keys {sorted(spec)}") from None
    try:
        factory = _REGISTRY[(kind, name)]
    except KeyError:
        names = available(kind)
        listing = ", ".join(names) if names else "none registered"
        raise ValueError(f"unknown {kind}: {name!r} (available: {listing})") from None
    return factory(**params)


def load_plugins() -> None:
    """Import every package that declares a ``ragkit.plugins`` entry point."""
    for entry_point in entry_points(group="ragkit.plugins"):
        entry_point.load()
