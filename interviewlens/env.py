"""Minimal .env loader (no dependency).

Reads KEY=VALUE lines from a .env file in the project root and sets any that
aren't already in the environment. Good enough for local dev; in production you'd
use real secret management.
"""
from __future__ import annotations
import os


def load_dotenv(path: str | None = None) -> None:
    if path is None:
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        path = os.path.join(root, ".env")
    if not os.path.exists(path):
        return
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, value = line.partition("=")
            key, value = key.strip(), value.strip().strip('"').strip("'")
            os.environ.setdefault(key, value)
