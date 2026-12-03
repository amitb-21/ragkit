"""Tests for metadata filter semantics (shared by every store)."""

from __future__ import annotations

from typing import Any

import pytest

from ragkit.models import Filter
from ragkit.stores.filters import matches


@pytest.mark.parametrize(
    ("metadata", "flt", "expected"),
    [
        ({"a": 1}, None, True),
        ({"a": 1}, Filter(), True),
        ({}, Filter(), True),
        # equals
        ({"kind": "faq"}, Filter(equals={"kind": "faq"}), True),
        ({"kind": "faq"}, Filter(equals={"kind": "policy"}), False),
        ({"kind": "faq"}, Filter(equals={"other": "faq"}), False),  # missing key never matches
        ({"n": 3}, Filter(equals={"n": 3}), True),
        ({"acl": ["a", "b"]}, Filter(equals={"acl": ["a", "b"]}), True),  # exact value
        ({"acl": ["a", "b"]}, Filter(equals={"acl": ["a"]}), False),
        ({"flag": False}, Filter(equals={"flag": False}), True),
        # any_of: a scalar must be one of the options
        ({"team": "hr"}, Filter(any_of={"team": ["hr", "eng"]}), True),
        ({"team": "ops"}, Filter(any_of={"team": ["hr", "eng"]}), False),
        # any_of: a list matches if any element is an option
        ({"acl": ["hr", "x"]}, Filter(any_of={"acl": ["hr"]}), True),
        ({"acl": ["x", "y"]}, Filter(any_of={"acl": ["hr"]}), False),
        ({"acl": []}, Filter(any_of={"acl": ["hr"]}), False),  # empty ACL is closed
        ({"other": 1}, Filter(any_of={"acl": ["hr"]}), False),  # missing ACL is closed
        ({"acl": ["hr"]}, Filter(any_of={"acl": []}), False),  # no options matches nothing
        # both kinds are combined with AND
        (
            {"acl": ["hr"], "kind": "faq"},
            Filter(equals={"kind": "faq"}, any_of={"acl": ["hr"]}),
            True,
        ),
        (
            {"acl": ["hr"], "kind": "faq"},
            Filter(equals={"kind": "x"}, any_of={"acl": ["hr"]}),
            False,
        ),
        (
            {"acl": ["hr"], "kind": "faq"},
            Filter(equals={"kind": "faq"}, any_of={"acl": ["eng"]}),
            False,
        ),
        # every any_of key must match
        ({"a": "x", "b": "y"}, Filter(any_of={"a": ["x"], "b": ["y"]}), True),
        ({"a": "x", "b": "z"}, Filter(any_of={"a": ["x"], "b": ["y"]}), False),
    ],
)
def test_filter_semantics(metadata: dict[str, Any], flt: Filter | None, expected: bool) -> None:
    assert matches(metadata, flt) is expected
