"""Evaluation on a hand-made set of questions with known legal basis.

Retrieval is scored against the exact articles that answer each question. Answers are scored
by the facts they must contain (numbers, terms), by the sources they cite, and by whether
the system declines questions that statutes cannot answer.
"""

from __future__ import annotations

import json
import re
import statistics
import time
from datetime import datetime
from pathlib import Path

from src.rag.pipeline import RAGPipeline
from src.rag.prompts import NO_ANSWER
from src.utils.logger import setup_logger

logger = setup_logger("evaluation")

EVAL_TOP_K = 5


def normalise_label(label: str) -> str:
    return re.sub(r"^(Art\.|§)\s*", "", label).strip(" .")


def is_expected(act_id: str, label: str, expected: list[dict]) -> bool:
    """An empty provision list means that any provision of the act is acceptable."""
    return any(
        e["act"] == act_id and (not e["provisions"] or normalise_label(label) in e["provisions"]) for e in expected
    )


def facts_present(text: str, facts: list[str]) -> bool:
    """Every fact is a regular expression; alternatives are separated with "|"."""
    text = re.sub(r"\s+", " ", text)
    return all(re.search(fact, text, re.IGNORECASE) for fact in facts)


def is_refusal(text: str) -> bool:
    return NO_ANSWER[:22].lower() in text.lower()


def first_rank(flags: list[bool]) -> int:
    return next((i for i, ok in enumerate(flags, start=1) if ok), 0)


def retrieval_summary(ranks: list[int], context_ok: list[bool]) -> dict[str, float]:
    n = len(ranks)
    return {
        "questions": n,
        "hit@1": round(sum(r == 1 for r in ranks) / n, 3),
        "hit@5": round(sum(1 <= r <= 5 for r in ranks) / n, 3),
        "mrr": round(sum(1 / r for r in ranks if r) / n, 3),
        "facts_in_context": round(sum(context_ok) / n, 3),
    }


def evaluate_retrieval(retriever, questions: list[dict]) -> list[dict]:
    rows = []
    for q in questions:
        hits = retriever.search(q["question"], EVAL_TOP_K)
        good = [is_expected(h.act_id, h.label, q["expected"]) for h in hits]
        rows.append(
            {
                "id": q["id"],
                "split": q["split"],
                "question": q["question"],
                "rank": first_rank(good),
                "facts_in_context": any(ok and facts_present(h.text, q["facts"]) for ok, h in zip(good, hits)),
                "best_similarity": round(max((h.similarity for h in hits), default=0.0), 3),
                "top": [f"{h.act_id} {h.label}" for h in hits],
            }
        )
    return rows


def evaluate_answers(pipeline: RAGPipeline, questions: list[dict]) -> list[dict]:
    rows = []
    for number, q in enumerate(questions, start=1):
        started = time.perf_counter()
        answer = pipeline.run(q["question"], EVAL_TOP_K)
        cited = [s for s in answer.sources if s["cited"]]
        row = {
            "id": q["id"],
            "split": q["split"],
            "question": q["question"],
            "answer": answer.text,
            "cited": [s["citation"] for s in cited],
            "unsupported_numbers": answer.unsupported_numbers,
            "refused": is_refusal(answer.text),
            "seconds": round(time.perf_counter() - started, 2),
        }
        if q["expected"]:
            row["facts_ok"] = not row["refused"] and facts_present(answer.text, q["facts"])
            row["cites_expected"] = any(is_expected(s["act_id"], s["label"], q["expected"]) for s in cited)
        rows.append(row)
        logger.info("[%d/%d] %s", number, len(questions), q["question"])
    return rows


def _rate(values: list[bool]) -> float:
    return round(sum(values) / len(values), 3) if values else 0.0


def run_evaluation(questions_path: Path, output_path: Path, with_answers: bool = True) -> dict:
    questions = json.loads(questions_path.read_text(encoding="utf-8"))
    answerable = [q for q in questions if q["expected"]]

    if with_answers:
        from src.rag.factory import build_pipeline

        pipeline = build_pipeline(use_cache=False)
        retriever = pipeline.retriever
    else:
        from src.rag.factory import build_retriever

        retriever = build_retriever()

    rows = evaluate_retrieval(retriever, answerable)
    report: dict = {
        "created": datetime.now().isoformat(timespec="seconds"),
        "index": retriever.store.stats(),
        "retrieval": {
            split: retrieval_summary(
                [r["rank"] for r in rows if split in ("all", r["split"])],
                [r["facts_in_context"] for r in rows if split in ("all", r["split"])],
            )
            for split in ("dev", "test", "all")
        },
        "retrieval_details": rows,
    }
    if with_answers:
        answers = evaluate_answers(pipeline, questions)
        report["answers"] = {}
        for split in ("dev", "test", "all"):
            part = [a for a in answers if split in ("all", a["split"])]
            real = [a for a in part if "facts_ok" in a]
            off_topic = [a for a in part if "facts_ok" not in a]
            report["answers"][split] = {
                "facts_correct": _rate([a["facts_ok"] for a in real]),
                "cites_expected_provision": _rate([a["cites_expected"] for a in real]),
                "off_topic_refused": _rate([a["refused"] for a in off_topic]),
                "unsupported_numbers": _rate([bool(a["unsupported_numbers"]) for a in real]),
                "median_seconds": round(statistics.median(a["seconds"] for a in real), 1),
            }
        report["answer_details"] = answers

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if not k.endswith("_details")}, ensure_ascii=False, indent=2))
    return report
