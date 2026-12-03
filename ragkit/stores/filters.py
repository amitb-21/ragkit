"""Metadata filter semantics, shared by every store (and by the keyword index).

``Filter.equals``: each key must be present and equal to the given value.
``Filter.any_of``: each key must be present; a scalar value must be one of the options, a list
value matches if any element is. A missing key, an empty list and an empty options list never
match, so access control is closed by default. Both kinds combine with AND.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from ragkit.models import Filter


def matches(metadata: Mapping[str, Any], flt: Filter | None) -> bool:
    if flt is None:
        return True
    for key, value in flt.equals.items():
        if key not in metadata or metadata[key] != value:
            return False
    for key, options in flt.any_of.items():
        if key not in metadata:
            return False
        actual = metadata[key]
        values = actual if isinstance(actual, list | tuple | set | frozenset) else [actual]
        if not any(v in options for v in values):
            return False
    return True


def is_unrestricted(flt: Filter | None) -> bool:
    return flt is None or (not flt.equals and not flt.any_of)
