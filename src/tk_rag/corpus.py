"""The Labor Code corpus: one record per article."""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent / "data"
CORPUS_FILE = DATA_DIR / "labor_code.jsonl"
META_FILE = DATA_DIR / "labor_code.meta.json"


@dataclass(frozen=True)
class Article:
    number: str
    title: str
    part: str
    section: str
    chapter: str
    text: str
    repealed: bool
    url: str

    @property
    def heading(self) -> str:
        return f"Статья {self.number}. {self.title}"

    @property
    def paragraphs(self) -> list[str]:
        return [p for p in self.text.split("\n") if p.strip()]


class Corpus:
    def __init__(self, articles: list[Article], meta: dict | None = None) -> None:
        self.articles = articles
        self.meta = meta or {}
        self._by_number = {a.number: a for a in articles}

    @classmethod
    def load(cls, path: Path | str | None = None) -> Corpus:
        path = Path(path or os.environ.get("TK_RAG_CORPUS") or CORPUS_FILE)
        articles = []
        with path.open(encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    articles.append(Article(**json.loads(line)))
        meta_path = path.with_suffix(".meta.json")
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
        return cls(articles, meta)

    def __len__(self) -> int:
        return len(self.articles)

    def get(self, number: str) -> Article | None:
        return self._by_number.get(normalize_article_number(number))

    @cached_property
    def edition(self) -> str:
        return self.meta.get("edition") or "unknown"


def normalize_article_number(number: str) -> str:
    """'ст. 22.1' -> '22.1', ' 80 ' -> '80'."""
    match = re.search(r"\d+(?:\.\d+)*", str(number))
    return match.group(0) if match else str(number).strip()
