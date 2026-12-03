"""Tests for the component registry and entry-point plugin discovery."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest

from ragkit import registry


@pytest.fixture(autouse=True)
def _isolated_registry(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setattr(registry, "_REGISTRY", {})
    yield


def test_register_and_create_passes_params() -> None:
    @registry.register("widget", "basic")
    class Basic:
        def __init__(self, size: int, label: str = "x") -> None:
            self.size = size
            self.label = label

    made = registry.create("widget", {"type": "basic", "size": 3})
    assert isinstance(made, Basic)
    assert (made.size, made.label) == (3, "x")


def test_create_does_not_mutate_the_spec() -> None:
    @registry.register("widget", "basic")
    class Basic:
        def __init__(self, size: int) -> None:
            self.size = size

    spec = {"type": "basic", "size": 1}
    registry.create("widget", spec)
    assert spec == {"type": "basic", "size": 1}


def test_register_twice_with_same_name_raises() -> None:
    @registry.register("widget", "basic")
    class First:
        pass

    with pytest.raises(ValueError, match="duplicate component widget/basic"):

        @registry.register("widget", "basic")
        class Second:
            pass


def test_same_name_in_different_kinds_is_allowed() -> None:
    @registry.register("widget", "same")
    class A:
        pass

    @registry.register("gadget", "same")
    class B:
        pass

    assert isinstance(registry.create("gadget", {"type": "same"}), B)


def test_create_unknown_type_lists_available_names() -> None:
    @registry.register("widget", "alpha")
    class Alpha:
        pass

    @registry.register("widget", "beta")
    class Beta:
        pass

    @registry.register("other", "gamma")
    class Gamma:
        pass

    with pytest.raises(ValueError) as exc:
        registry.create("widget", {"type": "nope"})
    message = str(exc.value)
    assert "unknown widget: 'nope'" in message
    assert "alpha" in message
    assert "beta" in message
    assert "gamma" not in message


def test_create_unknown_kind_says_nothing_is_registered() -> None:
    with pytest.raises(ValueError, match=r"unknown widget: 'x'.*none registered"):
        registry.create("widget", {"type": "x"})


def test_create_without_type_key_is_a_clear_error() -> None:
    with pytest.raises(ValueError, match="type"):
        registry.create("widget", {"size": 1})


def test_available_is_sorted() -> None:
    for name in ("b", "a", "c"):
        registry.register("widget", name)(type(name, (), {}))
    assert registry.available("widget") == ["a", "b", "c"]
    assert registry.available("nothing") == []


def test_plugin_declared_through_entry_point_is_discovered(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "ragkit_testplugin.py").write_text(
        "from ragkit.registry import register\n\n\n"
        '@register("embedder", "plugin-test")\n'
        "class PluginEmbedder:\n"
        "    def __init__(self, dim: int = 4) -> None:\n"
        "        self.dim = dim\n",
        encoding="utf-8",
    )
    dist_info = tmp_path / "ragkit_testplugin-0.0.1.dist-info"
    dist_info.mkdir()
    (dist_info / "METADATA").write_text(
        "Metadata-Version: 2.1\nName: ragkit-testplugin\nVersion: 0.0.1\n", encoding="utf-8"
    )
    (dist_info / "entry_points.txt").write_text(
        "[ragkit.plugins]\ntestplugin = ragkit_testplugin\n", encoding="utf-8"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.delitem(__import__("sys").modules, "ragkit_testplugin", raising=False)

    assert registry.available("embedder") == []
    registry.load_plugins()
    assert registry.available("embedder") == ["plugin-test"]
    made = registry.create("embedder", {"type": "plugin-test", "dim": 8})
    assert made.dim == 8
