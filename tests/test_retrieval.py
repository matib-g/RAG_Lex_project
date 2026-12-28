from dataclasses import replace

from src.data_ingestion.parser import ActInfo, Chunk, parse_act
from src.database.store import LegalStore
from src.rag.retriever import HybridRetriever, expand_query
from src.utils.text import lemmatize
from tests.conftest import LABOUR_CODE, FakeEmbedder


def test_lemmatize_joins_inflected_forms():
    assert lemmatize("świadczenia postojowego") == lemmatize("Świadczenie postojowe")
    assert lemmatize("Czy to jest art. 15zq?")[-1] == "15zq"


def test_expand_query_translates_abbreviations():
    assert "ograniczoną odpowiedzialnością" in expand_query("kapitał spółki z o.o.")
    assert "towarów i usług" in expand_query("stawka vat")


def test_search_returns_provision_with_metadata(retriever):
    hit = retriever.search("ile dni urlopu ma pracownik", top_k=1)[0]
    assert (hit.label, hit.act_id, hit.rank) == ("Art. 154", "DU_2020_1320", 1)
    assert hit.citation == "Art. 154, Ustawa z dnia 26 czerwca 1974 r. Kodeks pracy (Dz.U. 2020 poz. 1320)"
    assert hit.url.endswith("id=WDU20200001320")
    assert hit.in_force


def test_repealed_act_is_flagged(retriever):
    hit = retriever.search("świadczenie postojowe", top_k=1)[0]
    assert hit.label == "Art. 15zq"
    assert not hit.in_force
    assert hit.status_note == "akt już nie obowiązuje"


def test_replaced_consolidated_text_is_not_called_repealed(retriever):
    hit = retriever.search("ile dni urlopu ma pracownik", top_k=1)[0]
    old_text = replace(hit, act_type="Obwieszczenie", status="wygaśnięcie aktu")
    assert old_text.in_force and "nowszy tekst jednolity" in old_text.status_note
    assert not replace(old_text, act_type="Rozporządzenie").in_force


def test_bm25_accepts_fts_syntax_in_question(store):
    assert store.search_text('urlop" OR (NEAR * -', 5)
    assert store.search_text("?!", 5) == []


def test_reindexing_replaces_the_act(store, labour_info):
    before = store.stats()
    chunks = parse_act(LABOUR_CODE, labour_info)
    store.replace_acts([labour_info], chunks, FakeEmbedder().encode([c.search_text for c in chunks]))
    assert store.stats() == before
    assert store.vectors.count() == before["chunks"]


def test_long_provision_is_cut_around_the_match(retriever, store):
    retriever.max_provision_chars = 60
    hit = retriever.search("wymiar urlopu", top_k=1)[0]
    assert hit.text.endswith("(...)") or len(hit.text) <= 60


class KeywordReranker:
    def score(self, question, passages):
        return [5.0 if "nadliczbowych" in p else -1.0 for p in passages]


def test_reranker_decides_the_order(store):
    hits = HybridRetriever(store, FakeEmbedder(), KeywordReranker()).search("urlop pracownika", top_k=2)
    assert hits[0].label == "Art. 151¹" and hits[0].relevance == 5.0


def test_identical_provision_from_two_acts_is_returned_once(store, retriever, labour_info):
    copy = replace(labour_info, pos=99)
    chunks = parse_act(LABOUR_CODE, copy)
    store.replace_acts([copy], chunks, FakeEmbedder().encode([c.search_text for c in chunks]))
    labels = [h.label for h in retriever.search("wymiar urlopu pracownika", top_k=5)]
    assert labels.count("Art. 154") == 1


def test_temporary_provision_follows_the_article_it_changes(tmp_path):
    info = ActInfo("DU", 2020, 106, title="Ustawa o podatku", type="Ustawa")
    late = "Przepisy przejściowe"

    def chunk(label, text, section=""):
        provision = f"{info.act_id}:{label}"
        return Chunk(f"{provision}:0", info.act_id, provision, label, info.title, section, "", text, 0)

    chunks = [
        chunk("Art. 41", "Art. 41. Stawka podatku wynosi 22%."),
        chunk(
            "Art. 146a",
            "Art. 146a. W okresie od dnia 1 stycznia 2011 r. do dnia 31 grudnia 2018 r. "
            "stawka, o której mowa w art. 41, wynosi 24%.",
            late,
        ),
        chunk(
            "Art. 146aa",
            "Art. 146aa. W okresie od dnia 1 stycznia 2019 r. stawka, o której mowa w art. 41 ust. 1, wynosi 23%.",
            late,
        ),
    ]
    store = LegalStore(tmp_path / "index")
    store.replace_acts([info], chunks, FakeEmbedder().encode([c.search_text for c in chunks]))
    assert [o["label"] for o in store.get_overrides(info.act_id, "Art. 41")] == ["Art. 146aa"]
    assert store.get_overrides(info.act_id, "Art. 4") == []
    store.close()
