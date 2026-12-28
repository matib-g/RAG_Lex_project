"""Search index: SQLite keeps texts, metadata and a BM25 index; ChromaDB keeps vectors.

Both are embedded databases living in one directory, so the whole index can be rebuilt,
copied or thrown away without any server.
"""

from __future__ import annotations

import re
import sqlite3
import threading
from collections.abc import Iterable
from pathlib import Path

import chromadb
import numpy as np

from src.data_ingestion.parser import ActInfo, Chunk
from src.utils.config import INDEX_COLLECTION, INDEX_DIR
from src.utils.logger import setup_logger
from src.utils.text import lemmatize

logger = setup_logger("store")

_SCHEMA = """
CREATE TABLE IF NOT EXISTS acts (
    act_id TEXT PRIMARY KEY, publisher TEXT, year INTEGER, pos INTEGER,
    title TEXT, type TEXT, status TEXT, promulgation TEXT
);
CREATE TABLE IF NOT EXISTS chunks (
    id INTEGER PRIMARY KEY, chunk_id TEXT UNIQUE, act_id TEXT, provision_id TEXT, seq INTEGER,
    label TEXT, act_title TEXT, section TEXT, amends TEXT, text TEXT
);
CREATE INDEX IF NOT EXISTS idx_chunks_act ON chunks(act_id);
CREATE INDEX IF NOT EXISTS idx_chunks_provision ON chunks(provision_id, seq);
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
    context, body, tokenize = "unicode61 remove_diacritics 0 tokenchars '⁰¹²³⁴⁵⁶⁷⁸⁹'"
);
"""
_CHROMA_BATCH = 5000

_TEMPORARY = re.compile(
    r"(?:Art\.\s*\S+\s*)?(?:1\.\s*)?W okresie od dnia \d+ \w+ \d{4} r\.(?: do dnia \d+ \w+ (?P<end>\d{4}))?"
)


class LegalStore:
    def __init__(self, index_dir: Path = INDEX_DIR, collection: str = INDEX_COLLECTION):
        index_dir = Path(index_dir)
        index_dir.mkdir(parents=True, exist_ok=True)
        # FastAPI serves requests from a thread pool; one guarded connection is enough here.
        self._lock = threading.RLock()
        self.db = sqlite3.connect(index_dir / "lex.sqlite3", check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.executescript(_SCHEMA)
        self.chroma = chromadb.PersistentClient(
            path=str(index_dir / "chroma"),
            settings=chromadb.Settings(anonymized_telemetry=False),
        )
        self.vectors = self.chroma.get_or_create_collection(
            collection, configuration={"hnsw": {"space": "cosine", "ef_construction": 200, "ef_search": 200}}
        )

    # --- writing -----------------------------------------------------------------

    def replace_acts(self, acts: list[ActInfo], chunks: list[Chunk], embeddings) -> None:
        """Insert acts with their chunks; a previous version of the same act is removed first."""
        with self._lock, self.db:
            stale: list[int] = []
            for act in acts:
                stale += [r["id"] for r in self.db.execute("SELECT id FROM chunks WHERE act_id = ?", (act.act_id,))]
            for start in range(0, len(stale), 500):
                batch = stale[start : start + 500]
                marks = ",".join("?" * len(batch))
                self.db.execute(f"DELETE FROM chunks_fts WHERE rowid IN ({marks})", batch)
                self.db.execute(f"DELETE FROM chunks WHERE id IN ({marks})", batch)
                self.vectors.delete(ids=[str(i) for i in batch])

            self.db.executemany(
                "INSERT OR REPLACE INTO acts VALUES (?,?,?,?,?,?,?,?)",
                [(a.act_id, a.publisher, a.year, a.pos, a.title, a.type, a.status, a.promulgation) for a in acts],
            )
            first = self.db.execute("SELECT COALESCE(MAX(id), 0) + 1 FROM chunks").fetchone()[0]
            ids = list(range(first, first + len(chunks)))
            self.db.executemany(
                "INSERT INTO chunks VALUES (?,?,?,?,?,?,?,?,?,?)",
                [
                    (i, c.chunk_id, c.act_id, c.provision_id, c.seq, c.label, c.act_title, c.section, c.amends, c.text)
                    for i, c in zip(ids, chunks)
                ],
            )
            self.db.executemany(
                "INSERT INTO chunks_fts(rowid, context, body) VALUES (?,?,?)",
                [
                    (i, " ".join(lemmatize(f"{c.act_title} {c.section} {c.label}")), " ".join(lemmatize(c.text)))
                    for i, c in zip(ids, chunks)
                ],
            )
            for start in range(0, len(chunks), _CHROMA_BATCH):
                part = slice(start, start + _CHROMA_BATCH)
                self.vectors.add(
                    ids=[str(i) for i in ids[part]],
                    embeddings=embeddings[part],
                    metadatas=[{"act_id": c.act_id} for c in chunks[part]],
                )

    def update_metadata(self, acts: Iterable[ActInfo]) -> None:
        with self._lock, self.db:
            self.db.executemany(
                "UPDATE acts SET title=?, type=?, status=?, promulgation=? WHERE act_id=?",
                [(a.title, a.type, a.status, a.promulgation, a.act_id) for a in acts],
            )

    # --- searching ---------------------------------------------------------------

    def search_vectors(self, embedding, limit: int) -> list[tuple[int, float]]:
        """Nearest chunks as (id, cosine similarity)."""
        if self.vectors.count() == 0:
            return []
        res = self.vectors.query(query_embeddings=[embedding], n_results=limit, include=["distances"])
        return [(int(i), 1.0 - d) for i, d in zip(res["ids"][0], res["distances"][0])]

    def similarities(self, embedding, ids: list[int]) -> dict[int, float]:
        """Cosine similarity of the given chunks, for results found only by BM25."""
        if not ids:
            return {}
        res = self.vectors.get(ids=[str(i) for i in ids], include=["embeddings"])
        return {int(i): float(np.dot(vector, embedding)) for i, vector in zip(res["ids"], res["embeddings"])}

    def search_text(self, query: str, limit: int, context_weight: float = 0.5) -> list[tuple[int, float]]:
        """BM25 over lemmas as (id, score), higher is better."""
        terms = list(dict.fromkeys(lemmatize(query)))
        if not terms:
            return []
        match = " OR ".join(f'"{t}"' for t in terms)
        with self._lock:
            rows = self.db.execute(
                "SELECT rowid, bm25(chunks_fts, ?, 1.0) AS s FROM chunks_fts "
                "WHERE chunks_fts MATCH ? ORDER BY s LIMIT ?",
                (context_weight, match, limit),
            ).fetchall()
        return [(r["rowid"], -r["s"]) for r in rows]

    def get_chunks(self, ids: list[int]) -> dict[int, dict]:
        if not ids:
            return {}
        marks = ",".join("?" * len(ids))
        with self._lock:
            rows = self.db.execute(
                f"""SELECT c.*, a.publisher, a.year, a.pos, a.type, a.status, a.title AS full_title
                    FROM chunks c JOIN acts a USING (act_id) WHERE c.id IN ({marks})""",
                ids,
            ).fetchall()
        return {r["id"]: dict(r) for r in rows}

    def get_provision(self, provision_id: str) -> list[dict]:
        """All chunks of one article, in order."""
        with self._lock:
            rows = self.db.execute(
                "SELECT id, seq, text FROM chunks WHERE provision_id = ? ORDER BY seq", (provision_id,)
            ).fetchall()
        return [dict(r) for r in rows]

    def get_overrides(self, act_id: str, label: str) -> list[dict]:
        """Temporary provisions of the same act that change the given article.

        The VAT Act is the best-known case: Art. 41 says 22%, but Art. 146aa replaces it with 23%.
        """
        if not label.startswith("Art. "):
            return []
        with self._lock:
            rows = self.db.execute(
                """SELECT c.*, a.publisher, a.year, a.pos, a.type, a.status, a.title AS full_title
                   FROM chunks c JOIN acts a USING (act_id)
                   WHERE c.act_id = ? AND c.label != ? AND c.text LIKE '%W okresie od dnia%'
                     AND (c.section LIKE '%przejściow%' OR c.section LIKE '%epizodyczn%') ORDER BY c.id""",
                (act_id, label),
            ).fetchall()
        reference = re.compile(rf"o któr\w+ mowa w art\. {re.escape(label[5:])}(?!\w)")
        found = {}
        for row in rows:
            opening = _TEMPORARY.match(row["text"])
            if not opening or not reference.search(row["text"]):
                continue
            if opening["end"] and int(opening["end"]) < row["year"]:
                continue  # expired before the act was published
            found.setdefault(row["provision_id"], dict(row))
        return list(found.values())

    def stats(self) -> dict:
        with self._lock:
            acts = self.db.execute("SELECT COUNT(*) FROM acts").fetchone()[0]
            chunks = self.db.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
            years = [r[0] for r in self.db.execute("SELECT DISTINCT year FROM acts ORDER BY year")]
        return {"acts": acts, "chunks": chunks, "years": years}

    def close(self) -> None:
        with self._lock:
            self.db.close()
