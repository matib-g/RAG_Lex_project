from src.data_ingestion.chunking import split_lines
from src.data_ingestion.parser import ActInfo, parse_act
from tests.conftest import AMENDING_ACT, LABOUR_CODE


def test_consolidated_act_is_split_into_articles(labour_info):
    chunks = {c.label: c for c in parse_act(LABOUR_CODE, labour_info)}
    # Art. 9 belongs to the announcement and art. 155 is repealed.
    assert set(chunks) == {"Art. 154", "Art. 151¹"}
    article = chunks["Art. 154"]
    assert article.act_title == "Ustawa z dnia 26 czerwca 1974 r. Kodeks pracy"
    assert article.section == "Rozdział I Urlopy wypoczynkowe"
    assert article.chunk_id == "DU_2020_1320#part_2/chpt_1-arti_154:0"


def test_points_are_separate_lines_without_footnotes(labour_info):
    article = next(c for c in parse_act(LABOUR_CODE, labour_info) if c.label == "Art. 154")
    assert article.text.splitlines()[-2:] == [
        "1) 20 dni - jeżeli pracownik jest zatrudniony krócej niż 10 lat;",
        "2) 26 dni - jeżeli pracownik jest zatrudniony co najmniej 10 lat.",
    ]
    assert "przypis" not in article.text


def test_quoted_article_is_its_own_provision_and_names_the_amended_act():
    chunks = {c.label: c for c in parse_act(AMENDING_ACT, ActInfo("DU", 2020, 568, title="Ustawa zmieniająca"))}
    assert chunks["Art. 15zq"].amends == "zmiana w ustawie z dnia 2 marca 2020 r. o zwalczaniu COVID-19"
    assert "świadczenie postojowe" not in chunks["Art. 1"].text


def test_unstructured_document_is_kept():
    html = "<html><body><h1><span>Oświadczenie</span></h1><p>Umowa weszła w życie dnia 2 sierpnia 2020 r.</p></body></html>"
    (chunk,) = parse_act(html, ActInfo("DU", 2020, 1))
    assert chunk.label == "treść"
    assert "Umowa weszła w życie" in chunk.text


def test_split_lines_respects_limit_and_keeps_all_words():
    lines = ["1. " + "słowo " * 100, "2. Krótki ustęp.", "3. " + "x" * 500]
    chunks = split_lines(lines, 200)
    assert max(map(len, chunks)) <= 200
    assert " ".join(chunks).split().count("słowo") == 100
    assert "".join(chunks).count("x") == 500


def test_split_lines_does_not_break_after_abbreviation():
    text = "Kwotę określa art. 5 ust. 2 ustawy (Dz. U. poz. 10). Następne zdanie jest osobne."
    assert split_lines([text], 60)[0].endswith("poz. 10).")


def test_table_rows_keep_empty_cells():
    html = """<div class="parts"><table><tr><td></td><td>ponad</td><td>do</td></tr>
    <tr><td></td><td>&nbsp;</td><td><div>85 528</div></td></tr><tr><td></td><td></td><td></td></tr></table></div>"""
    (chunk,) = parse_act(html, ActInfo("DU", 2020, 1))
    assert chunk.text == "ponad | do\n- | 85 528"
