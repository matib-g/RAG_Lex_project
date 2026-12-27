"""Hybrid retrieval: vector search + BM25, fused with Reciprocal Rank Fusion."""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass, field

from src.database.store import LegalStore
from src.models.embedding import EmbeddingModel
from src.utils.logger import setup_logger

logger = setup_logger("retriever")

RRF_K = 60
CANDIDATES = 60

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
    def in_force(self) -> bool:
        return not self.status.lower().startswith(_NOT_IN_FORCE)


def expand_query(query: str) -> str:
    for pattern, replacement in _EXPANSIONS.items():
        query = re.sub(pattern, replacement, query, flags=re.IGNORECASE)
    return query


class HybridRetriever:
    def __init__(
        self,
        store: LegalStore,
        embedder: EmbeddingModel,
        dense_weight: float = 1.0,
        text_weight: float = 1.0,
        max_provision_chars: int = 2200,
    ):
        self.store = store
        self.embedder = embedder
        self.dense_weight = dense_weight
        self.text_weight = text_weight
        self.max_provision_chars = max_provision_chars

    def search(self, query: str, top_k: int = 5) -> list[Hit]:
        query = expand_query(query)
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

        ranked = sorted(groups.values(), key=group_score, reverse=True)[:top_k]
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
                    text=self._provision_text(best["provision_id"], matched),
                    score=group_score(items),
                    similarity=max((similarity.get(i, 0.0) for i in matched), default=0.0),
                    rank=rank,
                    matched_ids=matched,
                )
            )
        return hits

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
