"""Answer quality of the agent end to end, on eval/questions.jsonl.

Runs the agent (a local model with TK_RAG_LLM=openai, otherwise Claude) on every question of
the chosen splits, writes one JSON line per question and a report. A question counts as:
  cited   the answer has a verified quote (found word for word in the article) from an
          expected article;
  named   an expected article is quoted or named in the answer, verified or not;
  clean   the answer came back by the schema with no warnings: every quote was found in its
          article and every article named in the answer was opened by the model.
Also reported: quotes verified of all quotes, answers the model marked as not from the Code,
stop reasons, tool calls, time and tokens.

The expected articles are the ones from the retrieval eval. Sometimes another article also
answers the question, so "cited" is a lower bound; every miss is listed in the report.

The prompt and the loop are checked on dev only. Test and holdout run once with the final
setup, and nothing is changed after their results are seen.

  python eval/run_agent_eval.py --split dev --limit 5
  python eval/run_agent_eval.py --split test --split holdout --out eval/agent-results-qwen9b.jsonl
  python eval/run_agent_eval.py --rescore eval/agent-results-qwen9b.jsonl --report eval/agent-report-qwen9b.md

The run resumes: questions already in --out are skipped.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from collections import Counter
from dataclasses import asdict
from datetime import date
from pathlib import Path

HERE = Path(__file__).resolve().parent


def load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def run(questions: list[dict], out: Path | None) -> list[dict]:
    from tk_rag.agent import llm_mode, make_agent
    from tk_rag.index import get_retriever, retrieval_mode

    if not llm_mode():
        sys.exit("No model: set TK_RAG_LLM=openai (a local model) or ANTHROPIC_API_KEY.")
    retriever = get_retriever()
    agent = make_agent(retriever)
    done = {r["id"] for r in load_jsonl(out)} if out else set()
    records = []
    for i, q in enumerate(questions, 1):
        if q["id"] in done:
            continue
        start = time.perf_counter()
        record = {"id": q["id"], "split": q["split"], "question": q["question"], "expected": q["expected"]}
        try:
            result = agent.ask(q["question"])
            record.update(asdict(result))
        except Exception as exc:  # a failed call is a result too
            record.update(error=f"{type(exc).__name__}: {exc}", stop_reason="error")
        record["seconds"] = round(time.perf_counter() - start, 2)
        record["retrieval"] = retrieval_mode()
        records.append(record)
        if out:
            with out.open("a", encoding="utf-8", newline="\n") as fh:
                fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        status = "cited" if is_cited(record) else ("named" if is_named(record) else "miss")
        print(
            f"[{i}/{len(questions)}] #{q['id']} {record['seconds']:.1f} s {record['stop_reason']} {status}",
            flush=True,
        )
    return records


def cited_articles(record: dict, verified_only: bool) -> set[str]:
    return {
        c["article"] for c in record.get("citations") or [] if not verified_only or c["status"] == "verified"
    }


def is_cited(record: dict) -> bool:
    return bool(cited_articles(record, True) & set(record["expected"]))


def is_named(record: dict) -> bool:
    from tk_rag.agent import labor_code_refs

    named = cited_articles(record, False) | set(labor_code_refs(record.get("answer") or ""))
    return bool(named & set(record["expected"]))


def is_clean(record: dict) -> bool:
    return record.get("stop_reason") == "end_turn" and not record.get("warnings") and not record.get("error")


def score(records: list[dict]) -> dict:
    n = len(records)
    quotes = [c for r in records for c in r.get("citations") or []]
    warnings = [w for r in records for w in r.get("warnings") or []]
    seconds = sorted(r["seconds"] for r in records)
    usage = [r.get("usage") or {} for r in records]
    return {
        "n": n,
        "cited": sum(map(is_cited, records)),
        "named": sum(map(is_named, records)),
        "clean": sum(map(is_clean, records)),
        "quotes": len(quotes),
        "quotes_verified": sum(c["status"] == "verified" for c in quotes),
        "quotes_unknown_article": sum(c["status"] == "unknown_article" for c in quotes),
        "named_not_opened": sum("не открывала" in w for w in warnings),
        "named_not_in_code": sum("такой статьи в ТК РФ нет" in w for w in warnings),
        "not_from_code": sum(
            r.get("answered_from_code") is False and r["stop_reason"] == "end_turn" for r in records
        ),
        "stop_reasons": dict(Counter(r["stop_reason"] for r in records)),
        "tool_calls": statistics.mean(len(r.get("tool_calls") or []) for r in records) if n else 0,
        "opened_article": sum(
            any(t["name"] == "get_article" for t in r.get("tool_calls") or []) for r in records
        ),
        "median_s": statistics.median(seconds) if n else 0,
        "p95_s": seconds[min(n - 1, round(0.95 * (n - 1)))] if n else 0,
        "input_tokens": statistics.mean(u.get("input_tokens", 0) for u in usage) if n else 0,
        "output_tokens": statistics.mean(u.get("output_tokens", 0) for u in usage) if n else 0,
    }


def report(records: list[dict], note: str = "") -> str:
    records = sorted(records, key=lambda r: r["id"])
    models = sorted({r.get("model") or "?" for r in records})
    splits = Counter(r["split"] for r in records)
    retrieval = sorted({r.get("retrieval") or "?" for r in records})
    s = score(records)
    n = s["n"]

    def share(k: int, total: int = n) -> str:
        return f"{k} из {total} ({k / total:.0%})" if total else "—"

    lines = [
        f"# Ответы агента: {', '.join(models)}",
        "",
        f"{date.today().isoformat()}. Вопросов: {n} ({', '.join(f'{k} {v}' for k, v in splits.items())}). "
        f"Поиск: {', '.join(retrieval)}. Скрипт: eval/run_agent_eval.py.",
    ]
    if note:
        lines += ["", note]
    lines += [
        "",
        "| Метрика | Значение |",
        "|---|---|",
        f"| Ожидаемая статья процитирована, цитата найдена в тексте | {share(s['cited'])} |",
        f"| Ожидаемая статья процитирована или названа | {share(s['named'])} |",
        f"| Ответ без предупреждений проверки | {share(s['clean'])} |",
        f"| Цитат найдено в тексте статей | {share(s['quotes_verified'], s['quotes'])} |",
        f"| Цитат из несуществующих статей | {s['quotes_unknown_article']} |",
        f"| Статья названа в ответе, но не открыта | {s['named_not_opened']} |",
        f"| Названа статья, которой в ТК РФ нет | {s['named_not_in_code']} |",
        f"| Модель ответила «в кодексе ответа нет» | {s['not_from_code']} |",
        f"| Открыла хотя бы одну статью (get_article) | {share(s['opened_article'])} |",
        f"| Вызовов инструментов на вопрос, в среднем | {s['tool_calls']:.1f} |",
        f"| Время на вопрос: медиана / p95 | {s['median_s']:.1f} с / {s['p95_s']:.1f} с |",
        f"| Токенов на вопрос в среднем: вход / выход | {s['input_tokens']:.0f} / {s['output_tokens']:.0f} |",
        f"| Как закончился ответ | {', '.join(f'{k}: {v}' for k, v in sorted(s['stop_reasons'].items()))} |",
        "",
        "Ожидаемые статьи взяты из оценки поиска. Иногда на вопрос отвечает и другая статья, "
        "поэтому первая строка — нижняя граница; все промахи ниже.",
        "",
        "## Промахи: ожидаемой статьи нет среди проверенных цитат",
        "",
    ]
    for r in records:
        if is_cited(r):
            continue
        quoted = ", ".join(f"{c['article']} ({c['status']})" for c in r.get("citations") or []) or "нет"
        answer = (r.get("answer") or r.get("error") or "").replace("\n", " ")
        lines.append(
            f"- #{r['id']} ({r['split']}) {r['question']} Ожидалось: {', '.join(r['expected'])}. "
            f"Цитаты: {quoted}. Остановка: {r['stop_reason']}."
        )
        if r.get("warnings"):
            lines.append(f"  Предупреждения: {' '.join(r['warnings'])}")
        lines.append(f"  Ответ: {answer[:300]}{'…' if len(answer) > 300 else ''}")
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--questions", type=Path, default=HERE / "questions.jsonl")
    parser.add_argument("--split", action="append", choices=["dev", "test", "holdout"])
    parser.add_argument("--limit", type=int, help="only the first N questions")
    parser.add_argument("--out", type=Path, help="JSON lines with every answer; the run resumes from it")
    parser.add_argument("--rescore", type=Path, help="score a saved run, no model calls")
    parser.add_argument("--report", type=Path, help="write the report here")
    parser.add_argument("--note", default="", help="a paragraph for the report header")
    args = parser.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    if args.rescore:
        records = load_jsonl(args.rescore)
    else:
        questions = load_jsonl(args.questions)
        if args.split:
            questions = [q for q in questions if q["split"] in args.split]
        questions = questions[: args.limit] if args.limit else questions
        records = run(questions, args.out)
        if args.out:
            wanted = {q["id"] for q in questions}
            records = [r for r in load_jsonl(args.out) if r["id"] in wanted]
    text = report(records, args.note)
    if args.report:
        args.report.write_text(text, encoding="utf-8", newline="\n")
    print("\n" + text.split("## Промахи")[0].rstrip())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
