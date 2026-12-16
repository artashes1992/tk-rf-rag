"""Vercel entry point: the FastAPI app from src/tk_rag."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from tk_rag.api import app  # noqa: E402

__all__ = ["app"]
