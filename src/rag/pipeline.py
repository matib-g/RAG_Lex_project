"""Question -> retrieval -> grounded answer."""

from __future__ import annotations

import re
import time
from collections.abc import Iterator
from dataclasses import dataclass, field

from src.models.llm import LlamaModel
from src.rag.prompts import EXAMPLE, NO_ANSWER, SYSTEM_PROMPT, USER_TEMPLATE
from src.rag.retriever import Hit, HybridRetriever
from src.utils.cache import AnswerCache
from src.utils.config import MAX_GEN_TOKENS, TOP_K_RETRIEVAL
from src.utils.logger import setup_logger

logger = setup_logger("rag_pipeline")

# When even the best hit scores below the threshold, the question is not about statutes.
# Calibrated on the "dev" questions, where the scores of both groups do not overlap.
MIN_RELEVANCE = 0.6  # reranker score
MIN_SIMILARITY = 0.55  # cosine similarity, used without the reranker
_TEMPLATE_RESERVE = 64
_SECTION_NUMBER = re.compile(r"^(Księga|Część|Tytuł|Dział|Rozdział|Oddział)\s+\S+\s*", re.IGNORECASE)
_CITATION = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")


# "a dla dziecka?", "i ile to trwa?"
_CONTINUATION = re.compile(r"^(a|i|ale|oraz|no a|czyli)\s", re.IGNORECASE)
# "kto ją finansuje?"; checked in short questions only, longer ones usually explain the pronoun
_PRONOUN = re.compile(r"\b(ją|jej|jego|go|je|ich|nich|nim|niej|nią|tego|tej|tym|temu|to|wtedy)\b", re.IGNORECASE)
_SHORT_QUESTION_WORDS = 6


@dataclass
class Answer:
    question: str
    text: str = ""
    sources: list[dict] = field(default_factory=list)
    from_cache: bool = False
    unsupported_numbers: list[str] = field(default_factory=list)
    timings: dict[str, float] = field(default_factory=dict)


def is_follow_up(question: str) -> bool:
    if _CONTINUATION.match(question.strip()):
        return True
    return len(question.split()) <= _SHORT_QUESTION_WORDS and bool(_PRONOUN.search(question))


def find_context(question: str, history: list[str]) -> str:
    """The earlier question a follow-up refers to, or "" when the question stands on its own.

    Rewriting follow-ups with the LLM was tried first. The 8B model repeated short ones
    unchanged, or replaced a self-contained question with the previous one.
    """
    if not is_follow_up(question):
        return ""
    return next((q.strip() for q in reversed(history) if not is_follow_up(q)), "")


def is_on_topic(hits: list[Hit]) -> bool:
    scores = [h.relevance for h in hits if h.relevance is not None]
    if scores:
        return max(scores) >= MIN_RELEVANCE
    return any(h.similarity >= MIN_SIMILARITY for h in hits)


def section_topic(section: str) -> str:
    """ "Dział II Spółka akcyjna > Rozdział 1 Powstanie spółki" -> "Spółka akcyjna, Powstanie spółki"."""
    names = (_SECTION_NUMBER.sub("", part) for part in section.split(" > ")[-2:])
    return ", ".join(n for n in names if n)


def source_dict(hit: Hit) -> dict:
    return {
        "id": hit.rank,
        "act_id": hit.act_id,
        "citation": hit.citation,
        "label": hit.label,
        "act_title": hit.act_title,
        "journal_ref": hit.journal_ref,
        "amends": hit.amends,
        "section": hit.section,
        "status": hit.status,
        "in_force": hit.in_force,
        "status_note": hit.status_note,
        "url": hit.url,
        "text": hit.text,
        "similarity": round(hit.similarity, 4),
        "cited": False,
    }


def mark_cited(text: str, sources: list[dict]) -> str:
    """Flag the sources used in the answer and drop references to sources that do not exist."""
    valid = {s["id"] for s in sources}
    used: set[int] = set()

    def replace(match: re.Match) -> str:
        numbers = [n for n in (int(x) for x in match.group(1).split(",")) if n in valid]
        used.update(numbers)
        return f"[{', '.join(map(str, numbers))}]" if numbers else ""

    text = _CITATION.sub(replace, text)
    for source in sources:
        source["cited"] = source["id"] in used
    if used:  # the model sometimes appends the refusal sentence to a complete answer
        text = text.replace(NO_ANSWER, "")
    return re.sub(r" +([.,])", r"\1", text).strip()


def unsupported_numbers(text: str, question: str, sources: list[dict]) -> list[str]:
    """Numbers in the answer that occur neither in the sources nor in the question.

    Amounts, rates and deadlines are what a small model is most likely to recall from its
    training data instead of the provision, and what a reader is most likely to rely on.
    """

    def numbers(value: str) -> list[str]:
        value = re.sub(r"(?<=\d)[\s\xa0](?=\d{3}\b)", "", value)  # "85 528" -> "85528"
        value = re.sub(r"(?<=\d)\.(?=\d{3}\b)", "", value)
        return re.findall(r"\d+(?:,\d+)?", value)

    known = set(numbers(question))
    for source in sources:
        known.update(numbers(f"{source['citation']} {source['amends']} {source['text']}"))
    text = _CITATION.sub("", text)
    text = re.sub(r"^\s*\d+\.\s", "", text, flags=re.MULTILINE)  # numbering of list items
    return [n for n in dict.fromkeys(numbers(text)) if n not in known]


class RAGPipeline:
    def __init__(self, retriever: HybridRetriever, llm: LlamaModel, cache: AnswerCache | None = None):
        self.retriever = retriever
        self.llm = llm
        self.cache = cache

    def build_messages(self, question: str, hits: list[Hit]) -> tuple[list[dict], list[Hit]]:
        """Fit as many sources as the context window allows; return the ones that were used."""
        budget = self.llm.n_ctx - MAX_GEN_TOKENS - _TEMPLATE_RESERVE
        budget -= self.llm.count_tokens(
            SYSTEM_PROMPT + "".join(m["content"] for m in EXAMPLE) + USER_TEMPLATE + question
        )
        blocks: list[str] = []
        used: list[Hit] = []
        for hit in hits:
            # The section often says what an article is about ("Spółka akcyjna"), its text does not.
            about = ", ".join(p for p in (hit.act_title, section_topic(hit.section), hit.label) if p)
            about += f" ({hit.amends})" if hit.amends else ""
            block = f"[{hit.rank}] {about}\n{hit.text}"
            cost = self.llm.count_tokens(block) + 2
            if cost > budget:
                break
            budget -= cost
            blocks.append(block)
            used.append(hit)
        user = USER_TEMPLATE.format(context="\n\n".join(blocks), question=question)
        return [{"role": "system", "content": SYSTEM_PROMPT}, *EXAMPLE, {"role": "user", "content": user}], used

    def stream(self, question: str, top_k: int = TOP_K_RETRIEVAL, history: list[str] | None = None) -> Iterator[dict]:
        """Yield "sources", then "token" events, then "done" with the final answer."""
        started = time.perf_counter()
        question = question.strip()
        context = find_context(question, history or [])
        search_question = f"{context} {question}" if context else question

        key = ""
        if self.cache:
            key = self.cache.key(search_question.lower(), top_k, self.llm.name, self.retriever.store.stats())
            if cached := self.cache.get(key):
                yield {"type": "sources", "sources": cached["sources"], "search_question": search_question}
                yield {"type": "done", **cached, "from_cache": True}
                return

        hits = self.retriever.search(search_question, top_k)
        retrieval_s = time.perf_counter() - started
        if not is_on_topic(hits):
            yield {"type": "sources", "sources": [], "search_question": search_question}
            yield {
                "type": "done",
                "text": NO_ANSWER,
                "sources": [],
                "unsupported_numbers": [],
                "from_cache": False,
                "timings": {"retrieval_s": round(retrieval_s, 3), "total_s": round(retrieval_s, 3)},
            }
            return

        prompt_question = f"{question} (chodzi o wcześniejsze pytanie: {context})" if context else question
        messages, used = self.build_messages(prompt_question, hits)
        sources = [source_dict(h) for h in used]
        yield {"type": "sources", "sources": sources, "search_question": search_question}

        text = ""
        for token in self.llm.stream(messages):
            text += token
            yield {"type": "token", "text": token}
        text = mark_cited(text, sources)
        total_s = time.perf_counter() - started
        result = {
            "text": text,
            "sources": sources,
            "unsupported_numbers": unsupported_numbers(text, search_question, sources),
            "timings": {"retrieval_s": round(retrieval_s, 3), "total_s": round(total_s, 3)},
        }
        logger.info("Answered in %.1fs (retrieval %.2fs)", total_s, retrieval_s)
        if self.cache:
            self.cache.set(key, result)
        yield {"type": "done", **result, "from_cache": False}

    def run(self, question: str, top_k: int = TOP_K_RETRIEVAL, history: list[str] | None = None) -> Answer:
        final = {}
        for event in self.stream(question, top_k, history):
            if event["type"] == "done":
                final = event
        fields = ("text", "sources", "from_cache", "unsupported_numbers", "timings")
        return Answer(question, **{name: final[name] for name in fields})
