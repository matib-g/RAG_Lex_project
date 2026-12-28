"""RAG Lex command line interface."""

import argparse
import json
import sys
from pathlib import Path

from src.utils.config import INDEX_DIR, TOP_K_RETRIEVAL


def cmd_ingest(args) -> None:
    """Download the missing acts of a year and index them."""
    from src.data_ingestion.workflow import run_update
    from src.database.store import LegalStore
    from src.models.embedding import EmbeddingModel

    print(json.dumps(run_update(LegalStore(), EmbeddingModel(), args.publisher, args.year, args.limit), indent=2))


def cmd_reindex(args) -> None:
    """Index all acts already present on disk."""
    from src.data_ingestion.indexer import index_files
    from src.database.store import LegalStore
    from src.models.embedding import EmbeddingModel

    print(json.dumps(index_files(LegalStore(), EmbeddingModel()), indent=2))


def cmd_search(args) -> None:
    """Retrieval only: show matching provisions without running the LLM."""
    from src.rag.factory import build_retriever

    for hit in build_retriever().search(args.question, args.top_k):
        print(f"[{hit.rank}] {hit.citation}")
        print(f"    podobieństwo {hit.similarity:.2f} | {hit.status_note or hit.status}\n    {hit.url}")
        print("    " + hit.text[:300].replace("\n", "\n    ") + "\n")


def cmd_ask(args) -> None:
    """Answer one question, or start a conversation when no question is given."""
    from src.rag.factory import build_pipeline

    pipeline = build_pipeline(use_cache=not args.no_cache)

    def answer(question: str, history: list[str]) -> None:
        streamed = False
        for event in pipeline.stream(question, args.top_k, history):
            if event["type"] == "token":
                streamed = True
                print(event["text"], end="", flush=True)
            elif event["type"] == "done":
                print("" if streamed else event["text"])
                if event["sources"]:
                    print("\nŹródła:")
                for s in event["sources"]:
                    print(
                        f" {'*' if s['cited'] else ' '}[{s['id']}] {s['citation']}\n"
                        f"     {s['status_note'] or s['status']}\n     {s['url']}"
                    )

    if args.question:
        answer(args.question, [])
        return
    print("Zadaj pytanie (pusty wiersz lub Ctrl+D kończy rozmowę).")
    history: list[str] = []
    while True:
        try:
            question = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not question:
            break
        answer(question, history)
        history.append(question)


def cmd_evaluate(args) -> None:
    from src.evaluation.eval import run_evaluation

    run_evaluation(Path(args.questions), Path(args.output), with_answers=not args.retrieval_only)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="RAG Lex: pytania i odpowiedzi na podstawie Dziennika Ustaw")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("ingest", help="pobierz brakujące akty z API Sejmu i zaindeksuj je")
    p.add_argument("--publisher", default="DU", choices=["DU", "MP"], help="DU = Dziennik Ustaw, MP = Monitor Polski")
    p.add_argument("--year", type=int, default=2020)
    p.add_argument("--limit", type=int, default=None, help="maksymalna liczba pobieranych aktów")
    p.set_defaults(func=cmd_ingest)

    p = sub.add_parser("reindex", help="zaindeksuj ponownie akty z dysku")
    p.set_defaults(func=cmd_reindex)

    p = sub.add_parser("search", help="wyszukaj przepisy bez generowania odpowiedzi")
    p.add_argument("question")
    p.add_argument("--top-k", type=int, default=TOP_K_RETRIEVAL)
    p.set_defaults(func=cmd_search)

    p = sub.add_parser("ask", help="zadaj pytanie lub rozpocznij rozmowę")
    p.add_argument("question", nargs="?")
    p.add_argument("--top-k", type=int, default=TOP_K_RETRIEVAL)
    p.add_argument("--no-cache", action="store_true")
    p.set_defaults(func=cmd_ask)

    p = sub.add_parser("evaluate", help="zmierz jakość na zbiorze pytań kontrolnych")
    p.add_argument("--questions", default="eval/golden_set.json")
    p.add_argument("--output", default="eval/results.json")
    p.add_argument("--retrieval-only", action="store_true", help="bez uruchamiania modelu językowego")
    p.set_defaults(func=cmd_evaluate)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.command in {"search", "ask", "evaluate"} and not (INDEX_DIR / "lex.sqlite3").exists():
        sys.exit("Brak indeksu. Zbuduj go poleceniem: python main.py ingest --year 2020")
    args.func(args)


if __name__ == "__main__":
    main()
