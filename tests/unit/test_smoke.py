"""Smoke test: the package imports and exposes a version."""

import ragkit


def test_package_has_version() -> None:
    assert isinstance(ragkit.__version__, str)
    assert ragkit.__version__.count(".") >= 2
