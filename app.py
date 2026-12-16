"""Vercel entry point. Vercel's FastAPI support looks for `app` in app.py at the
project root; the app itself lives in src/tk_rag/api.py."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from tk_rag.api import app  # noqa: E402

__all__ = ["app"]
