# ⚖️ RAG Lex

[![CI](https://github.com/matib-g/RAG_Lex_project/actions/workflows/ci.yml/badge.svg)](https://github.com/matib-g/RAG_Lex_project/actions/workflows/ci.yml)

Asystent, który odpowiada na pytania o polskie prawo i przy każdej odpowiedzi podaje podstawę prawną. Działa w całości lokalnie: polski model językowy PLLuM 8B, wyszukiwarka i baza przepisów pracują na jednym komputerze, bez zewnętrznych API.

> **In English:** a fully local RAG system for Polish law. It parses 2,453 acts from the official Sejm API into articles, retrieves them with hybrid search (embeddings, BM25 on Polish lemmas and a cross-encoder reranker) and answers with the Polish PLLuM 8B model, citing the exact article. Quality is measured on a hand-made set of legal questions.

![Odpowiedź z podstawą prawną](docs/answer.jpg)

## Co potrafi

- Odpowiada na pytania zadane zwykłym językiem i wskazuje konkretny artykuł z linkiem do ISAP.
- Pokazuje status aktu (obowiązujący, uchylony) pobrany z API Sejmu i ostrzega, gdy akt już nie obowiązuje albo ogłoszono nowszy tekst jednolity.
- Rozumie pytania uzupełniające, na przykład „a po 10 latach pracy?".
- Odmawia odpowiedzi na pytania niezwiązane z prawem, bez uruchamiania modelu językowego.
- Strumieniuje odpowiedź na żywo i zapamiętuje ją w Redisie, jeśli jest dostępny.

## Jak to działa

```mermaid
flowchart LR
    subgraph Przygotowanie danych
        A[API Sejmu<br/>akty w HTML] --> B[Parser struktury<br/>artykuły i paragrafy]
        B --> C[(SQLite FTS5<br/>teksty i BM25)]
        B --> D[(ChromaDB<br/>embeddingi)]
    end
    subgraph Odpowiadanie na pytanie
        Q[Pytanie] --> E[Wyszukiwanie<br/>wektorowe + BM25]
        C --> E
        D --> E
        E --> F[Fuzja RRF<br/>60 przepisów]
        F --> G[Reranker<br/>5 przepisów]
        G --> H[PLLuM 8B]
        H --> I[Odpowiedź<br/>z numerami źródeł]
    end
```

| Etap | Rozwiązanie | Dlaczego |
|---|---|---|
| Podział tekstu | jeden fragment należy do jednego artykułu lub paragrafu | Cięcie co 1000 znaków rozdzielało przepisy i nie pozwalało podać artykułu |
| Kontekst fragmentu | tytuł aktu, rozdział i numer artykułu są częścią indeksowanego tekstu | Sam fragment „Wymiar urlopu wynosi: 1) 20 dni" nie mówi, o jaką ustawę chodzi |
| Wyszukiwanie leksykalne | BM25 na lematach (`simplemma`) | Polska odmiana: „świadczenia postojowego" musi trafić w „świadczenie postojowe" |
| Reranking | cross-encoder `sdadas/polish-reranker-base-ranknet` | Właściwy przepis był zwykle wśród kandydatów, ale rzadko na pierwszym miejscu |
| Generowanie | szablon rozmowy z pliku modelu, ponumerowane źródła | Numery nieistniejących źródeł są usuwane z odpowiedzi |
| Pytania spoza zakresu | próg wyniku rerankera | Model dostaje tylko pytania, na które przepisy mogą odpowiedzieć |

Gdy znaleziony artykuł jest czasowo zmieniony innym przepisem tej samej ustawy, oba trafiają do modelu razem. Dzięki temu na pytanie o podstawową stawkę VAT pada 23% (art. 146aa), a nie 22% z art. 41.

## Wyniki

Zestaw kontrolny to 46 ręcznie przygotowanych pytań: 40 z podaną podstawą prawną i 6 spoza zakresu. „Wersja pierwotna" to wcześniejszy kod tego projektu (stałe fragmenty tekstu, samo wyszukiwanie wektorowe) sprawdzony na tych samych pytaniach.

| Wyszukiwanie | Wersja pierwotna | Obecna |
|---|---|---|
| Właściwy akt lub przepis w pierwszej piątce | 80% (akt) | 97,5% (konkretny artykuł) |
| Fakty potrzebne do odpowiedzi w znalezionym tekście | 60% | 97,5% |

| Odpowiedzi PLLuM 8B | Wynik |
|---|---|
| Odpowiedź zawiera wymagane fakty (liczby, terminy, warunki) | 97,5% (39 z 40) |
| Odpowiedź powołuje się na oczekiwany przepis | 92,5% |
| Odmowa przy pytaniach spoza zakresu | 6 z 6 |
| Odpowiedzi z liczbą, której nie ma w źródłach | 0 |
| Mediana czasu odpowiedzi (Mac M4 Pro) | 12 s |

Jak czytać te liczby:

- Zestaw jest mały, jedno pytanie to 2,5 punktu procentowego.
- Parametry wyszukiwania dobrano na 21 pytaniach (`dev`). Na pozostałych 19 (`test`) właściwy przepis jest w piątce w 95% przypadków, a wymagane fakty w 95% odpowiedzi. Błędy na pytaniach testowych były analizowane podczas poprawiania promptu i zwiększania liczby przepisów dla rerankera, więc nie jest to niezależny pomiar i na nowych pytaniach wynik może być niższy.
- Fakty sprawdzają wyrażenia regularne. Nie wykryją zbędnego lub nieprecyzyjnego zdania obok poprawnej liczby.

Pełny raport z odpowiedziami jest w [eval/results.json](eval/results.json).

## Uruchomienie

Wymagania: Python 3.12, około 16 GB RAM i 10 GB miejsca na dysku. Na komputerach Mac z procesorem Apple model korzysta z GPU automatycznie.

```bash
git clone https://github.com/matib-g/RAG_Lex_project.git
cd RAG_Lex_project
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Model

Projekt używa modelu [Llama-PLLuM-8B-chat](https://huggingface.co/CYFRAGOVPL/Llama-PLLuM-8B-chat) w kwantyzacji Q4_K_M (4,6 GB):

```bash
mkdir -p models
curl -L -o models/Llama-PLLuM-8B-chat-Q4_K_M.gguf https://huggingface.co/mradermacher/Llama-PLLuM-8B-chat-GGUF/resolve/main/Llama-PLLuM-8B-chat.Q4_K_M.gguf
```

Model embeddingów i reranker pobierają się same przy pierwszym uruchomieniu.

### Dane

```bash
python main.py ingest --year 2020
```

Polecenie pobiera z API Sejmu brakujące akty z danego roku i je indeksuje. Cały rok 2020 to około 164 tys. fragmentów, na Macu M4 Pro indeksowanie trwa około 15 minut. Na próbę można dodać `--limit 100`. Kolejne lata dodaje się tym samym poleceniem.

### Aplikacja

```bash
uvicorn src.api.app:app --port 8000
```

```bash
streamlit run src/ui/app.py
```

Interfejs działa pod adresem http://localhost:8501, dokumentacja API pod http://localhost:8000/docs.

### Docker

Po pobraniu modelu:

```bash
docker compose up --build -d
docker compose exec api python main.py ingest --year 2020 --limit 100
docker compose restart api
```

Docker potrzebuje około 6 GB wolnej pamięci, a pierwszy start trwa kilka minut, bo pobierają się modele wyszukiwania. W kontenerze model działa na procesorze, więc na Macu odpowiedzi są wyraźnie wolniejsze niż przy uruchomieniu bezpośrednim. Porty zmienia się zmiennymi `API_PORT` i `UI_PORT`.

## Wiersz poleceń

| Polecenie | Działanie |
|---|---|
| `python main.py ask "Ile trwa urlop macierzyński?"` | odpowiedź na jedno pytanie, bez argumentu rozpoczyna rozmowę |
| `python main.py search "kaucja za mieszkanie"` | samo wyszukiwanie przepisów |
| `python main.py ingest --year 2021` | pobranie i zaindeksowanie brakujących aktów |
| `python main.py reindex` | ponowne zaindeksowanie aktów z dysku |
| `python main.py evaluate` | pomiar jakości na pytaniach kontrolnych |

## API

| Endpoint | Opis |
|---|---|
| `POST /api/v1/query` | pełna odpowiedź ze źródłami |
| `POST /api/v1/query/stream` | odpowiedź strumieniowana (Server-Sent Events) |
| `POST /api/v1/search` | samo wyszukiwanie przepisów |
| `GET /api/v1/health` | stan modelu i indeksu |
| `POST /api/v1/update` | aktualizacja indeksu w tle, wymaga nagłówka `X-Admin-Token` |

```bash
curl -s localhost:8000/api/v1/query -H 'Content-Type: application/json' -d '{"query": "Ile mam dni na zwrot towaru kupionego przez internet?"}'
```

Ustawienia są opisane w [.env.example](.env.example).

## Struktura

```
main.py                  wiersz poleceń
src/data_ingestion/      klient API Sejmu, parser aktów, indeksowanie
src/database/store.py    indeks: SQLite FTS5 i ChromaDB
src/models/              PLLuM (llama.cpp), embeddingi, reranker
src/rag/                 wyszukiwanie, prompty, generowanie odpowiedzi
src/evaluation/          pomiar jakości
src/api/, src/ui/        FastAPI i Streamlit
eval/golden_set.json     pytania kontrolne z podstawą prawną
tests/                   testy, nie wymagają pobierania modeli
```

## Testy

```bash
pip install -r requirements-dev.txt
pytest
ruff check .
```

## Ograniczenia

- Baza obejmuje Dziennik Ustaw z 2020 roku. Teksty jednolite z tego roku nie zawierają późniejszych zmian, dlatego interfejs pokazuje status aktu i link do ISAP.
- Poza zakresem są akty dostępne tylko w PDF (10 w roku 2020).
- Gdy kilka przepisów reguluje podobną sprawę, model może opisać tylko jeden z nich. Na pytanie o zwolnienie ze składek ZUS w 2020 roku odpowiada o rolnikach, choć dostaje też przepis o małych firmach.
- Model ma 8 miliardów parametrów i czasem pomija część warunków lub błędnie interpretuje przepis. Treść przepisu jest zawsze pokazana pod odpowiedzią.
- To narzędzie informacyjne, nie porada prawna.
