from src.rag.pipeline import RAGPipeline, mark_cited, unsupported_numbers
from src.rag.prompts import NO_ANSWER
from tests.conftest import FakeLLM


class FakeCache:
    def __init__(self):
        self.data = {}

    key = staticmethod(lambda *parts: repr(parts))

    def get(self, key):
        return self.data.get(key)

    def set(self, key, value):
        self.data[key] = value


def test_stream_event_order(pipeline):
    events = list(pipeline.stream("Ile dni urlopu ma pracownik?"))
    kinds = [e["type"] for e in events]
    assert kinds[0] == "sources" and kinds[-1] == "done" and set(kinds[1:-1]) == {"token"}


def test_answer_marks_cited_sources_and_drops_invalid_ones(pipeline):
    answer = pipeline.run("Ile dni urlopu ma pracownik?")
    assert "[1]" in answer.text and "[9]" not in answer.text
    assert [s["id"] for s in answer.sources if s["cited"]] == [1]


def test_unrelated_question_is_declined_without_calling_the_model(pipeline):
    answer = pipeline.run("Pogoda Krakowie jutro?")
    assert answer.text == NO_ANSWER and answer.sources == []
    assert pipeline.llm.calls == []


def test_sources_are_limited_by_context_window(pipeline):
    pipeline.llm.n_ctx = 1250
    hits = pipeline.retriever.search("urlop dodatek świadczenie", top_k=5)
    messages, used = pipeline.build_messages("urlop", hits)
    assert len(used) < len(hits)
    assert "Pytanie: urlop" in messages[-1]["content"]


def test_follow_up_is_rewritten(retriever):
    pipeline = RAGPipeline(retriever, FakeLLM("Ile dni urlopu ma pracownik po 10 latach?"))
    assert pipeline.condense("a po 10 latach?", ["Ile dni urlopu ma pracownik?"]).startswith("Ile dni urlopu")
    assert pipeline.condense("Ile dni urlopu?", []) == "Ile dni urlopu?"


def test_second_identical_question_comes_from_cache(pipeline):
    pipeline.cache = FakeCache()
    first = pipeline.run("Ile dni urlopu ma pracownik?")
    second = pipeline.run("ile dni urlopu ma pracownik?")
    assert not first.from_cache and second.from_cache
    assert first.text == second.text and len(pipeline.llm.calls) == 1


def test_mark_cited_handles_grouped_references():
    sources = [{"id": 1}, {"id": 2}]
    assert mark_cited("Tak [1, 2, 7].", sources) == "Tak [1, 2]."
    assert all(s["cited"] for s in sources)


def test_refusal_appended_to_an_answer_is_removed():
    assert mark_cited(f"Termin to 14 dni [1]. {NO_ANSWER}", [{"id": 1}]) == "Termin to 14 dni [1]."
    assert mark_cited(NO_ANSWER, [{"id": 1}]) == NO_ANSWER


def test_numbers_missing_from_sources_are_reported():
    sources = [{"citation": "Art. 27", "amends": "", "text": "| 85 528 | 17% | 18,30 zł"}]
    answer = "1. Stawka to 17% do 85 528 zł [1], a potem 12% do 120.000 zł w 2020 r."
    assert unsupported_numbers(answer, "Podatek w 2020?", sources) == ["12", "120000"]
