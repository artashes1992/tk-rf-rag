"""Retrieval quality on eval/questions.jsonl, no API key needed.

For each question the expected articles were checked against the text of the
Code. A question counts as found at k if any expected article is in the top k.
Prints hit@1, hit@3, hit@5 and MRR@10 for four retriever setups, so the effect
of each step is visible. The last one adds the rewrite rules written from the
dev misses of the first run (REWRITES and QUESTION_WORDS_RE in retrieval.py).
With --hybrid (needs `pip install -e ".[vector]"`) two more rows: embeddings
alone and the hybrid of the last BM25 setup and embeddings (hybrid.py).

The questions come in three splits:
  dev      ids 1-83, odd. Retrieval changes are tuned on its misses only.
  test     ids 2-84, even. Written together with dev, before the first run.
           The first run printed its misses once; nothing was tuned on them.
  holdout  ids 85-128. Written after that first run and before any tuning,
           and not run until tuning was done.

The embedding model and the hybrid setup were chosen on dev only, then test
and holdout were run once.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from tk_rag.corpus import Corpus
from tk_rag.retrieval import Retriever

HERE = Path(__file__).resolve().parent
SETUPS = {
    "BM25, только текст": {"expand": False, "rewrite": False, "title_weight": 1},
    "+ вес заголовка статьи": {"expand": False, "rewrite": False, "title_weight": 3},
    "+ бытовые слова → термины кодекса": {"expand": True, "rewrite": False, "title_weight": 3},
    "+ правила по промахам dev": {"expand": True, "rewrite": True, "title_weight": 3},
}
FINAL = "+ правила по промахам dev"
DENSE = "Векторы (e5-small), без BM25"
HYBRID = "Гибрид: BM25 + векторы, RRF"


def load_questions(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def evaluate(retriever: Retriever, questions: list[dict], depth: int = 10) -> tuple[dict, list[dict]]:
    found = {1: 0, 3: 0, 5: 0}
    reciprocal = 0.0
    misses = []
    for q in questions:
        ranked = [hit.article.number for hit in retriever.search(q["question"], top_k=depth)]
        rank = next((i for i, number in enumerate(ranked, 1) if number in q["expected"]), None)
        if rank:
            reciprocal += 1 / rank
            for k in found:
                found[k] += rank <= k
        if not rank or rank > 3:
            misses.append({**q, "rank": rank, "top3": ranked[:3]})
    n = len(questions)
    metrics = {f"hit@{k}": v / n for k, v in found.items()}
    metrics["MRR@10"] = reciprocal / n
    return metrics, misses


def print_table(title: str, questions: list[dict], retrievers: dict[str, Retriever]) -> None:
    print(f"\n{title}: {len(questions)} вопросов\n")
    print("| Поиск | hit@1 | hit@3 | hit@5 | MRR@10 |")
    print("|---|---|---|---|---|")
    for name, retriever in retrievers.items():
        metrics, _ = evaluate(retriever, questions)
        cells = " | ".join(f"{metrics[m]:.2f}" for m in ("hit@1", "hit@3", "hit@5", "MRR@10"))
        print(f"| {name} | {cells} |")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--questions", type=Path, default=HERE / "questions.jsonl")
    parser.add_argument(
        "--split",
        action="append",
        choices=["dev", "test", "holdout"],
        help="report only this split (repeatable)",
    )
    parser.add_argument(
        "--min-hit5", type=float, help="fail if the final setup scores lower on all questions"
    )
    parser.add_argument("--misses", action="store_true", help="list dev questions not in the top 3")
    parser.add_argument("--hybrid", action="store_true", help="add embeddings and the hybrid; it is final")
    args = parser.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    corpus = Corpus.load()
    questions = load_questions(args.questions)
    print(f"{len(questions)} вопросов, {len(corpus)} статей (редакция от {corpus.edition})")
    retrievers = {name: Retriever(corpus, **options) for name, options in SETUPS.items()}
    final = FINAL
    if args.hybrid:
        from tk_rag.hybrid import HybridRetriever

        retrievers[DENSE] = HybridRetriever(corpus, lexical=False)
        retrievers[HYBRID] = HybridRetriever(corpus, embedder=retrievers[DENSE].embedder)
        final = HYBRID
    for split in args.split or dict.fromkeys(q["split"] for q in questions):
        print_table(split, [q for q in questions if q["split"] == split], retrievers)
    if not args.split:
        print_table("all", questions, retrievers)

    if args.misses:
        # Only dev misses are listed: reading test or holdout misses would leak them into tuning.
        _, misses = evaluate(retrievers[final], [q for q in questions if q["split"] == "dev"])
        print("\nНе в топ-3 (dev):")
        for m in misses:
            print(f"  [{m['rank']}] {m['question']}  ожидалось {m['expected']}, топ-3 {m['top3']}")
    if args.min_hit5 is not None:
        metrics, _ = evaluate(retrievers[final], questions)
        if metrics["hit@5"] < args.min_hit5:
            print(f"\nhit@5 {metrics['hit@5']:.2f} < {args.min_hit5}", file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
