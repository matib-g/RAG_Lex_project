"""Hybrid retrieval: vector search + BM25, fused with Reciprocal Rank Fusion, then reranked."""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass, field

from src.database.store import LegalStore
from src.models.embedding import EmbeddingModel
from src.models.reranker import Reranker
from src.utils.config import RERANK_POOL
from src.utils.logger import setup_logger

logger = setup_logger("retriever")

# Chosen on the "dev" half of the evaluation set.
RRF_K = 10
CANDIDATES = 200
TEXT_WEIGHT = 0.5
FUSION_BONUS = 2.0  # how much the fused rank still counts next to the reranker score
MAX_RELEVANCE_GAP = 1.5  # provisions scored much lower than the best one only distract the LLM
RERANK_CHUNKS = 2  # best chunks of each provision that are scored

# Colloquial abbreviations people type vs. the wording used in statutes.
_EXPANSIONS = {
    r"\bsp(ółk\w+|\.)?\s*z\s*o\.?\s*o\.?": "spółka z ograniczoną odpowiedzialnością",
    r"\bVAT\b": "VAT podatek od towarów i usług",
    r"\bPIT\b": "PIT podatek dochodowy od osób fizycznych",
    r"\bCIT\b": "CIT podatek dochodowy od osób prawnych",
    r"\bL4\b": "zwolnienie lekarskie",
    r"\bnadgodzin\w*": "praca w godzinach nadliczbowych",
    r"\bprzez internet\b": "przez internet umowa zawarta na odległość",
    r"\bprawo jazdy\b": "prawo jazdy uprawnienie do kierowania pojazdami",
}
# Statuses for which the provision should not be presented as binding law.
_NOT_IN_FORCE = ("uchylony", "wygaśnięcie", "nieobowiązujący", "uznany za uchylony")


@dataclass
class Hit:
    """One provision (article or paragraph) found for a question."""

    provision_id: str
    act_id: str
    label: str
    act_title: str
    amends: str
    section: str
    status: str
    text: str
    score: float
    similarity: float
    relevance: float | None = None  # reranker score, unbounded
    act_type: str = ""
    rank: int = 0
    matched_ids: list[int] = field(default_factory=list)

    @property
    def journal_ref(self) -> str:
        publisher, year, pos = self.act_id.split("_")
        return f"{'M.P.' if publisher == 'MP' else 'Dz.U.'} {year} poz. {pos}"

    @property
    def citation(self) -> str:
        return f"{self.label}, {self.act_title} ({self.journal_ref})"

    @property
    def url(self) -> str:
        """Official page of the act in ISAP."""
        publisher, year, pos = self.act_id.split("_")
        return f"https://isap.sejm.gov.pl/isap.nsf/DocDetails.xsp?id=W{publisher}{year}{int(pos):07d}"

    @property
    def superseded(self) -> bool:
        """A consolidated text "expires" when a newer one is announced; the statute itself stays in force."""
        return self.act_type.lower() == "obwieszczenie" and self.status.lower().startswith("wygaśnięcie")

    @property
    def in_force(self) -> bool:
        return self.superseded or not self.status.lower().startswith(_NOT_IN_FORCE)

    @property
    def status_note(self) -> str:
        """What the reader should know before relying on this text."""
        if self.superseded:
            return "ogłoszono nowszy tekst jednolity, sprawdź aktualne brzmienie"
        return "" if self.in_force else "akt już nie obowiązuje"


def expand_query(query: str) -> str:
    for pattern, replacement in _EXPANSIONS.items():
        query = re.sub(pattern, replacement, query, flags=re.IGNORECASE)
    return query


class HybridRetriever:
    def __init__(
        self,
        store: LegalStore,
        embedder: EmbeddingModel,
        reranker: Reranker | None = None,
        dense_weight: float = 1.0,
        text_weight: float = TEXT_WEIGHT,
        max_provision_chars: int = 2200,
    ):
        self.store = store
        self.embedder = embedder
        self.reranker = reranker
        self.dense_weight = dense_weight
        self.text_weight = text_weight
        self.max_provision_chars = max_provision_chars

    def search(self, question: str, top_k: int = 5) -> list[Hit]:
        query = expand_query(question)
        embedding = self.embedder.encode([query])[0]
        dense = self.store.search_vectors(embedding, CANDIDATES) if self.dense_weight else []
        lexical = self.store.search_text(query, CANDIDATES) if self.text_weight else []
        similarity = dict(dense)

        fused: dict[int, float] = defaultdict(float)
        for weight, results in ((self.dense_weight, dense), (self.text_weight, lexical)):
            for rank, (chunk_id, _) in enumerate(results, start=1):
                fused[chunk_id] += weight / (RRF_K + rank)
        chunks = self.store.get_chunks(list(fused))

        # Several chunks of one article count as one result. The best chunk decides the
        # score, further matches add a little.
        groups: dict[str, list[tuple[float, dict]]] = defaultdict(list)
        for chunk_id, score in sorted(fused.items(), key=lambda x: -x[1]):
            if chunk_id in chunks:
                groups[chunks[chunk_id]["provision_id"]].append((score, chunks[chunk_id]))

        def group_score(items: list[tuple[float, dict]]) -> float:
            return items[0][0] + 0.1 * sum(s for s, _ in items[1:4])

        ranked = sorted(groups.values(), key=group_score, reverse=True)
        relevance: dict[str, float] = {}
        if self.reranker and ranked:
            ranked, relevance = self._rerank(question, ranked[:RERANK_POOL])
            floor = max(relevance.values()) - MAX_RELEVANCE_GAP
            ranked = [items for items in ranked if relevance[items[0][1]["provision_id"]] >= floor]
        ranked = self._with_overrides(self._without_duplicates(ranked)[:top_k])[:top_k]
        missing = [c["id"] for items in ranked for _, c in items if c["id"] not in similarity]
        similarity |= self.store.similarities(embedding, missing)
        hits = []
        for rank, items in enumerate(ranked, start=1):
            best = items[0][1]
            matched = [c["id"] for _, c in items]
            hits.append(
                Hit(
                    provision_id=best["provision_id"],
                    act_id=best["act_id"],
                    label=best["label"],
                    act_title=best["act_title"],
                    amends=best["amends"],
                    section=best["section"],
                    status=best["status"] or "",
                    act_type=best["type"] or "",
                    text=self._provision_text(best["provision_id"], matched),
                    score=group_score(items),
                    similarity=max((similarity.get(i, 0.0) for i in matched), default=0.0),
                    relevance=relevance.get(best["provision_id"]),
                    rank=rank,
                    matched_ids=matched,
                )
            )
        return hits

    @staticmethod
    def _without_duplicates(groups: list[list[tuple[float, dict]]]) -> list[list[tuple[float, dict]]]:
        """The same article is often published twice: in an amending act and in a consolidated text."""
        seen: set[tuple[str, str]] = set()
        unique = []
        for items in groups:
            chunk = items[0][1]
            key = (chunk["label"], " ".join(chunk["text"].split())[:200].lower())
            if key not in seen:
                seen.add(key)
                unique.append(items)
        return unique

    def _with_overrides(self, groups: list[list[tuple[float, dict]]]) -> list[list[tuple[float, dict]]]:
        """Put temporary provisions that change an article right after that article."""
        result: dict[str, list[tuple[float, dict]]] = {}
        for items in groups:
            score, chunk = items[0]
            result.setdefault(chunk["provision_id"], items)
            for override in self.store.get_overrides(chunk["act_id"], chunk["label"]):
                result.setdefault(override["provision_id"], [(score, override)])
        return list(result.values())

    def _rerank(self, question: str, groups: list[list[tuple[float, dict]]]) -> tuple[list, dict[str, float]]:
        """Order provisions by their best-matching chunk according to the cross-encoder."""
        passages, owners = [], []
        for items in groups:
            for _, chunk in items[:RERANK_CHUNKS]:
                header = " | ".join(p for p in (chunk["act_title"][:160], chunk["section"], chunk["label"]) if p)
                passages.append(f"{header}\n{chunk['text']}")
                owners.append(chunk["provision_id"])
        relevance: dict[str, float] = {}
        for owner, score in zip(owners, self.reranker.score(question, passages)):
            relevance[owner] = max(score, relevance.get(owner, float("-inf")))

        # Special rules for one profession often match a question as well as the general rule.
        # The first stage prefers the general one, so its rank is kept as a small bonus.
        def final_score(item: tuple[int, list]) -> float:
            position, items = item
            return relevance[items[0][1]["provision_id"]] + FUSION_BONUS * RRF_K / (RRF_K + position)

        return [items for _, items in sorted(enumerate(groups), key=final_score, reverse=True)], relevance

    def _provision_text(self, provision_id: str, matched: list[int]) -> str:
        """Whole article when it is short; otherwise the matching chunks with their neighbours."""
        parts = self.store.get_provision(provision_id)
        if sum(len(p["text"]) for p in parts) <= self.max_provision_chars:
            return "\n".join(p["text"] for p in parts)

        position = {p["id"]: i for i, p in enumerate(parts)}
        wanted = [position[i] for i in matched if i in position]
        order = list(dict.fromkeys(wanted + [n + d for n in wanted for d in (-1, 1) if 0 <= n + d < len(parts)]))
        chosen: set[int] = set()
        size = 0
        for i in order:
            if size + len(parts[i]["text"]) > self.max_provision_chars:
                continue
            chosen.add(i)
            size += len(parts[i]["text"])
        out: list[str] = []
        previous = -1
        for i in sorted(chosen):
            if i != previous + 1:
                out.append("(...)")
            out.append(parts[i]["text"])
            previous = i
        if previous != len(parts) - 1:
            out.append("(...)")
        return "\n".join(out)
