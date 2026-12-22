"""The one retriever the web app, the MCP server and the command line share.

TK_RAG_RETRIEVAL=bm25 (the default): lexical search, no extra dependencies.
TK_RAG_RETRIEVAL=hybrid: BM25 and embeddings fused by rank; needs `pip install "tk-rag[vector]"`.
"""

from __future__ import annotations

import os
import threading
from functools import lru_cache

from .corpus import Corpus
from .retrieval import Retriever

MODES = ("bm25", "hybrid")
_build_lock = threading.Lock()


def retrieval_mode() -> str:
    mode = os.environ.get("TK_RAG_RETRIEVAL", "bm25").strip().lower() or "bm25"
    if mode not in MODES:
        raise ValueError(f"TK_RAG_RETRIEVAL must be one of {MODES}, got {mode!r}")
    return mode


@lru_cache(maxsize=1)
def _build_retriever() -> Retriever:
    corpus = Corpus.load()
    if retrieval_mode() == "hybrid":
        from .hybrid import HybridRetriever

        return HybridRetriever(corpus)
    return Retriever(corpus)


def get_retriever() -> Retriever:
    # The page sends its first requests in parallel; the index is built once.
    with _build_lock:
        return _build_retriever()
