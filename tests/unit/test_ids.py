"""Tests for stable IDs and content hashing."""

from __future__ import annotations

import re

from ragkit.ids import content_hash, stable_id


def test_stable_id_is_deterministic_and_hex() -> None:
    first = stable_id("docs", "handbook.md", 0, 120)
    second = stable_id("docs", "handbook.md", 0, 120)
    assert first == second
    assert re.fullmatch(r"[0-9a-f]{32}", first)


def test_stable_id_changes_when_any_input_changes() -> None:
    base = ("docs", "handbook.md", 0, 120)
    reference = stable_id(*base)
    seen = {reference}
    variants = [
        ("other", "handbook.md", 0, 120),
        ("docs", "handbook2.md", 0, 120),
        ("docs", "handbook.md", 1, 120),
        ("docs", "handbook.md", 0, 121),
        ("docs", "handbook.md", 0),
        ("docs", "handbook.md", 0, 120, "extra"),
    ]
    for variant in variants:
        value = stable_id(*variant)
        assert value != reference, variant
        seen.add(value)
    assert len(seen) == len(variants) + 1


def test_stable_id_is_unambiguous_about_part_boundaries_and_order() -> None:
    assert stable_id("ab", "c") != stable_id("a", "bc")
    assert stable_id("a", "b") != stable_id("b", "a")
    assert stable_id("a", "") != stable_id("a")
    assert stable_id("1") != stable_id(1)


def test_stable_id_handles_unicode() -> None:
    assert stable_id("Straße", "日本") == stable_id("Straße", "日本")
    assert stable_id("Straße") != stable_id("Strasse")


def test_content_hash_depends_on_text_and_metadata_not_key_order() -> None:
    a = content_hash("hello", {"acl": ["hr"], "source": "x"})
    b = content_hash("hello", {"source": "x", "acl": ["hr"]})
    assert a == b
    assert re.fullmatch(r"[0-9a-f]{64}", a)
    assert content_hash("hello!", {"acl": ["hr"], "source": "x"}) != a
    assert content_hash("hello", {"acl": ["eng"], "source": "x"}) != a
    assert content_hash("hello") == content_hash("hello", {})
