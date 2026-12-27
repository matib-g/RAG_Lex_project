import json
from pathlib import Path

from src.evaluation.eval import evaluate_retrieval, facts_present, is_expected, retrieval_summary


def test_is_expected_compares_article_numbers():
    expected = [{"act": "DU_2020_1320", "provisions": ["154"]}, {"act": "DU_2020_1", "provisions": []}]
    assert is_expected("DU_2020_1320", "Art. 154", expected)
    assert not is_expected("DU_2020_1320", "Art. 15", expected)
    assert is_expected("DU_2020_1", "§ 7", expected)


def test_facts_accept_alternatives():
    assert facts_present("Urlop to\n20 dni albo dwadzieścia sześć dni", ["20 dni", "26 dni|dwadzieścia sześć"])
    assert not facts_present("Urlop to 20 dni", ["20 dni", "26 dni"])


def test_summary():
    assert retrieval_summary([1, 2, 0, 1], [True, True, False, True]) == {
        "questions": 4, "hit@1": 0.5, "hit@5": 0.75, "mrr": 0.625, "facts_in_context": 0.75,
    }  # fmt: skip


def test_evaluate_retrieval(retriever):
    question = {
        "id": "q", "split": "dev", "question": "Ile dni urlopu ma pracownik?",
        "expected": [{"act": "DU_2020_1320", "provisions": ["154"]}], "facts": ["20 dni", "26 dni"],
    }  # fmt: skip
    (row,) = evaluate_retrieval(retriever, [question])
    assert row["rank"] == 1 and row["facts_in_context"]


def test_golden_set_is_well_formed():
    questions = json.loads((Path(__file__).parent.parent / "eval/golden_set.json").read_text(encoding="utf-8"))
    assert len({q["id"] for q in questions}) == len(questions)
    assert {q["split"] for q in questions} == {"dev", "test"}
