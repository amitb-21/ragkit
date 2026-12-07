"""Prepare ``deploy/.env`` for the compose stack: a random database password, made once, and with
``--local-llm`` the settings that use the Ollama service instead of a paid model. Standard library
only; run it as ``uv run --no-project deploy/init_env.py``. The password is never printed."""

from __future__ import annotations

import argparse
import secrets
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env-file", type=Path, default=Path(__file__).with_name(".env"))
    parser.add_argument("--local-llm", action="store_true", help="use the Ollama service (free)")
    args = parser.parse_args()
    env_file: Path = args.env_file
    lines = env_file.read_text(encoding="utf-8").splitlines() if env_file.exists() else []
    names = [line.split("=", 1)[0].strip() for line in lines]

    def put(name: str, value: str, *, replace: bool) -> None:
        if name not in names:
            names.append(name)
            lines.append(f"{name}={value}")
        elif replace:
            lines[names.index(name)] = f"{name}={value}"

    put("POSTGRES_PASSWORD", secrets.token_urlsafe(24), replace=False)
    if args.local_llm:
        put("COMPOSE_PROFILES", "local-llm", replace=True)
        put("RAGKIT_CONFIG", "/app/deploy/config/local-llm.yaml", replace=True)
    env_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
    env_file.chmod(0o600)  # no effect on Windows
    print(f"wrote {env_file}")
    if not args.local_llm and "COMPOSE_PROFILES" not in names:
        print("for the hosted model, add RAG__LLM__API_KEY to that file (answers cost money)")


if __name__ == "__main__":
    main()
