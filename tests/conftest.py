"""Shared fakes: tests need neither the LLM file nor the embedding model."""

import zlib

import numpy as np
import pytest

from src.data_ingestion.parser import ActInfo, parse_act
from src.database.store import LegalStore
from src.rag.pipeline import RAGPipeline
from src.rag.retriever import HybridRetriever
from src.utils.text import lemmatize

LABOUR_CODE = """<html><head><title>x</title></head><body>
<h1><span>Obwieszczenie Marszałka</span></h1>
<div id="toc"><ul><li>Spis treści Rozdział I</li></ul></div>
<section id="part_1"><h2 class="part"><span>Treść obwieszczenia</span></h2>
  <div class="unit unit_arti" id="pass_1-arti_9" data-id="arti_9"><h3>Art.&nbsp;9.</h3><div class="unit-inner">
  <div data-template="xText">Przepis przejściowy, który nie powinien trafić do indeksu.</div></div></div>
</section>
<section id="part_2"><h2 class="part"><span>Załącznik - Tekst jednolity ustawy z dnia 26 czerwca 1974 r. Kodeks pracy</span></h2>
  <div class="unit unit_chpt" id="chpt_1"><h3><P>Rozdział I</P><P><B>Urlopy wypoczynkowe</B></P></h3><div class="unit-inner">
    <div class="unit unit_arti" id="chpt_1-arti_154" data-id="arti_154"><h3><B>Art.&nbsp;154.</B></h3><div class="unit-inner">
      <div class="unit unit_para" id="chpt_1-arti_154-para_1"><h3>§ 1.</h3><div class="unit-inner">
        <div data-template="xText">Wymiar urlopu wynosi:<A class="gloss-link tooltip"><sup>1)</sup><span>przypis</span></A></div>
        <div class="unit unit_pint" id="p1"><h3>1)</h3><div class="unit-inner"><div data-template="xText">20 dni - jeżeli pracownik jest zatrudniony krócej niż 10 lat;</div></div></div>
        <div class="unit unit_pint" id="p2"><h3>2)</h3><div class="unit-inner"><div data-template="xText">26 dni - jeżeli pracownik jest zatrudniony co najmniej 10 lat.</div></div></div>
      </div></div></div></div>
    <div class="unit unit_arti" id="chpt_1-arti_151_1" data-id="arti_151_1"><h3>Art.&nbsp;151<sup>1</sup>.</h3><div class="unit-inner">
      <div data-template="xText">Za pracę w godzinach nadliczbowych przysługuje dodatek w wysokości 100% wynagrodzenia.</div></div></div>
    <div class="unit unit_arti" id="chpt_1-arti_155" data-id="arti_155"><h3>Art.&nbsp;155.</h3><div class="unit-inner">
      <div data-template="xText">(uchylony)</div></div></div>
  </div></div>
</section><script>var tree = [];</script></body></html>"""

AMENDING_ACT = """<html><body><section id="part_1"><h2 class="part"><span>Treść ustawy</span></h2>
  <div class="unit unit_arti" id="arti_1" data-id="arti_1"><h3>Art.&nbsp;1.</h3><div class="unit-inner">
    <div data-template="xText">W ustawie z dnia 2 marca 2020 r. o zwalczaniu COVID-19 (Dz. U. poz. 374) po art. 15zp dodaje się art. 15zq w brzmieniu:</div>
    <div class="unit unit_arti" id="arti_1-arti_15zq" data-id="arti_15zq"><h3>Art.&nbsp;15zq.</h3><div class="unit-inner">
      <div data-template="xText">Osobie prowadzącej działalność gospodarczą przysługuje świadczenie postojowe.</div></div></div>
  </div></div></section></body></html>"""


class FakeEmbedder:
    """Bag of lemmas hashed to a vector: texts sharing words are similar."""

    def encode(self, texts, **_):
        out = np.zeros((len(texts), 256), dtype=np.float32)
        for row, text in enumerate(texts):
            for lemma in lemmatize(text):
                out[row, zlib.crc32(lemma.encode()) % 256] += 1
        return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-9)


class FakeLLM:
    name = "fake"
    n_ctx = 4096

    def __init__(self, reply="Urlop wynosi 20 albo 26 dni [1]. Zobacz też [9]."):
        self.reply = reply
        self.calls = []

    def count_tokens(self, text):
        return len(text) // 3

    def stream(self, messages, max_tokens=512):
        self.calls.append(messages)
        yield from (word + " " for word in self.reply.split(" "))

    def generate(self, messages, max_tokens=512):
        return "".join(self.stream(messages, max_tokens)).strip()

    def close(self):
        pass


@pytest.fixture
def labour_info():
    return ActInfo("DU", 2020, 1320, status="akt posiada tekst jednolity")


@pytest.fixture
def store(tmp_path, labour_info):
    store = LegalStore(tmp_path / "index")
    amending = ActInfo("DU", 2020, 568, title="Ustawa o zmianie ustawy o zwalczaniu COVID-19", status="uchylony")
    embedder = FakeEmbedder()
    for info, html in ((labour_info, LABOUR_CODE), (amending, AMENDING_ACT)):
        chunks = parse_act(html, info)
        store.replace_acts([info], chunks, embedder.encode([c.search_text for c in chunks]))
    yield store
    store.close()


@pytest.fixture
def retriever(store):
    return HybridRetriever(store, FakeEmbedder())


@pytest.fixture
def pipeline(retriever, monkeypatch):
    monkeypatch.setattr("src.rag.pipeline.MIN_SIMILARITY", 0.2)
    return RAGPipeline(retriever, FakeLLM())
