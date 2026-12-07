"""The migrations ship with the package: an installed wheel creates the tables (step 5.2).

Builds the wheel with ``uv``, so it needs the network the first time."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.integration

ROOT = Path(__file__).resolve().parents[2]

# Run with only the installed copy of ragkit ahead on the path, from a directory outside the source.
PROBE = """
import sys
sys.path.insert(0, sys.argv[1])
import ragkit
from ragkit.stores.postgres import connect, migrate
assert ragkit.__file__.startswith(sys.argv[1]), ragkit.__file__
db = connect(sys.argv[2])
migrate(db)
print(db.execute("SELECT count(*) FROM chunks").fetchone()[0], "chunks")
"""


def test_an_installed_wheel_creates_the_tables(pg_dsn: str, tmp_path: Path) -> None:
    uv = shutil.which("uv")
    assert uv is not None, "this test builds the wheel with uv"
    dist, site = tmp_path / "dist", tmp_path / "site"
    run = {"check": True, "capture_output": True, "text": True}
    subprocess.run([uv, "build", "--wheel", "--out-dir", str(dist), str(ROOT)], **run)
    (wheel,) = dist.glob("*.whl")
    subprocess.run(
        [
            uv,
            "pip",
            "install",
            "--no-deps",
            "--target",
            str(site),
            "--python",
            sys.executable,
            str(wheel),
        ],
        **run,
    )
    done = subprocess.run(
        [sys.executable, "-c", PROBE, str(site), pg_dsn],
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )
    assert done.returncode == 0, done.stderr[-600:]
    assert done.stdout.strip() == "0 chunks"
