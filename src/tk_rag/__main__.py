"""Command line: python -m tk_rag "вопрос" [--search]"""

from __future__ import annotations

import argparse
import sys

from .agent import llm_mode, make_agent
from .index import get_retriever


def main() -> int:
    parser = argparse.ArgumentParser(prog="tk_rag", description="Вопрос по Трудовому кодексу РФ")
    parser.add_argument("question")
    parser.add_argument("--search", action="store_true", help="только поиск, без языковой модели")
    parser.add_argument("-k", type=int, default=3, help="сколько статей показать")
    args = parser.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    retriever = get_retriever()  # TK_RAG_RETRIEVAL=hybrid for the hybrid search
    if args.search or not llm_mode():
        for hit in retriever.search(args.question, top_k=args.k):
            print(f"\n{hit.article.heading}\n  {hit.article.chapter}")
            for passage in hit.passages:
                print(f"  > {passage}")
        return 0

    result = make_agent(retriever).ask(args.question)
    print(result.answer)
    for c in result.citations:
        mark = "✓" if c.status == "verified" else "⚠"
        print(f"  {mark} ст. {c.article}: «{c.quote}»")
    for warning in result.warnings:
        print(f"  ⚠ {warning}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
