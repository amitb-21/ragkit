"""No password is written into the repository, not even a throwaway one for a test database
(CLAUDE.md: no secrets in code or Git; secret scanners rightly flag them)."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

PASSWORD_IN_URL = re.compile(r"://[^/\s\"'{}$]+:[^@/\s\"'{}$]+@")
PASSWORD_SETTING = re.compile(r"POSTGRES_PASSWORD\s*[=:]\s*[\"']?[A-Za-z0-9]")
# the design documents are kept as they are delivered
SKIPPED = ("docs/design/", "uv.lock")


def test_no_file_holds_a_literal_password() -> None:
    listed = subprocess.run(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.splitlines()
    found = []
    for name in listed:
        path = ROOT / name
        if name.startswith(SKIPPED) or not path.is_file():
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        for number, line in enumerate(text.splitlines(), start=1):
            if PASSWORD_IN_URL.search(line) or PASSWORD_SETTING.search(line):
                found.append(f"{name}:{number}")
    assert found == [], "literal passwords: " + ", ".join(found)
