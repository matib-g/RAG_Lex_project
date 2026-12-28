"""Streamlit chat for RAG Lex. Talks to the API only, it does not load any model itself."""

import json
import os

import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000").rstrip("/") + "/api/v1"
EXAMPLES = [
    "Ile dni urlopu wypoczynkowego przysługuje pracownikowi?",
    "Ile mam dni na zwrot towaru kupionego przez internet?",
    "Komu przysługiwało świadczenie postojowe w 2020 roku?",
    "Jaka kara grozi za znęcanie się nad zwierzętami?",
]

st.set_page_config(page_title="RAG Lex", page_icon="⚖️", layout="centered")


@st.cache_data(ttl=15, show_spinner=False)
def get_health() -> dict | None:
    try:
        response = requests.get(f"{API_URL}/health", timeout=3)
        return response.json() if response.ok else None
    except requests.RequestException:
        return None


def escape(text: str) -> str:
    """Statutes contain characters that Markdown would interpret (lists, "$", "*")."""
    for char in "\\*_$#<>`~":
        text = text.replace(char, "\\" + char)
    return text


def render_sources(sources: list[dict]) -> None:
    if not sources:
        return
    cited = [s for s in sources if s["cited"]]
    others = [s for s in sources if not s["cited"]]
    # When the model gave no references, show everything it was given.
    for title, group in (("Podstawa prawna", cited), ("Inne znalezione przepisy", others)):
        if not group:
            continue
        with st.expander(f"{title} ({len(group)})", expanded=False):
            for s in group:
                st.markdown(f"**[{s['id']}] {escape(s['label'])}** · {escape(s['act_title'])}")
                status = s["status"] or "brak danych"
                note = "" if s["in_force"] else " ⚠️ akt już nie obowiązuje"
                st.caption(f"{s['journal_ref']} · status aktu: {status}{note} · [zobacz w ISAP]({s['url']})")
                st.text(s["text"])


def render_answer(message: dict) -> None:
    st.markdown(message["content"])
    if numbers := message.get("unsupported_numbers"):
        st.warning(f"Tych liczb nie ma w znalezionych przepisach, sprawdź je: {', '.join(numbers)}")
    render_sources(message.get("sources", []))


def stream_answer(question: str, top_k: int, history: list[str]):
    """Yield events of the API stream."""
    body = {"query": question, "top_k": top_k, "history": history}
    with requests.post(f"{API_URL}/query/stream", json=body, stream=True, timeout=(5, 300)) as response:
        if response.status_code == 422:
            yield {"type": "error", "message": "Pytanie musi mieć od 3 do 1000 znaków."}
            return
        if not response.ok:
            yield {"type": "error", "message": "API nie jest gotowe. Sprawdź stan w panelu bocznym."}
            return
        response.encoding = "utf-8"
        for line in response.iter_lines(decode_unicode=True):
            if line and line.startswith("data: "):
                yield json.loads(line[6:])


def answer(question: str, top_k: int) -> None:
    history = [m["content"] for m in st.session_state.messages if m["role"] == "user"][-3:]
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(escape(question))

    with st.chat_message("assistant"):
        placeholder = st.empty()
        placeholder.markdown("*Szukam przepisów...*")
        text, result = "", None
        try:
            for event in stream_answer(question, top_k, history):
                if event["type"] == "sources" and event["sources"]:
                    placeholder.markdown(f"*Czytam {len(event['sources'])} przepisów...*")
                elif event["type"] == "token":
                    text += event["text"]
                    placeholder.markdown(text + "▌")
                elif event["type"] == "done":
                    result = event
                elif event["type"] == "error":
                    placeholder.error(event["message"])
                    return
        except requests.RequestException:
            placeholder.error("Utracono połączenie z API.")
            return
        if result is None:
            placeholder.error("Odpowiedź została przerwana.")
            return
        message = {
            "role": "assistant",
            "content": result["text"],
            "sources": result["sources"],
            "unsupported_numbers": result["unsupported_numbers"],
        }
        placeholder.empty()
        render_answer(message)
    st.session_state.messages.append(message)


st.session_state.setdefault("messages", [])

with st.sidebar:
    st.header("RAG Lex")
    health = get_health()
    if health is None:
        st.error("Brak połączenia z API")
    elif health["status"] != "ok":
        st.warning(f"API działa, ale nie jest gotowe: {health.get('detail') or health['status']}")
    else:
        index = health["index"]
        years = ", ".join(map(str, index["years"]))
        st.success("Gotowe do pracy")
        st.markdown(f"**Zakres:** Dziennik Ustaw {years}")
        st.markdown(f"**Akty prawne:** {index['acts']:,}".replace(",", " "))
        st.markdown(f"**Model:** {health['llm']}")
    top_k = st.slider("Liczba przepisów dla modelu", 1, 10, 5)
    if st.button("Nowa rozmowa", width="stretch"):
        st.session_state.messages = []
        st.rerun()
    st.caption("Narzędzie informacyjne, nie porada prawna. Przepisy mogły się zmienić, sprawdź ich status w ISAP.")

st.title("⚖️ RAG Lex")
st.markdown("Pytania o polskie prawo, odpowiedzi z podaną podstawą prawną.")

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        if message["role"] == "assistant":
            render_answer(message)
        else:
            st.markdown(escape(message["content"]))

picked = None
if not st.session_state.messages:
    columns = st.columns(2)
    for i, example in enumerate(EXAMPLES):
        if columns[i % 2].button(example, width="stretch"):
            picked = example

question = st.chat_input("O co chcesz zapytać?") or picked
if question:
    answer(question, top_k)
    if picked:
        st.rerun()
