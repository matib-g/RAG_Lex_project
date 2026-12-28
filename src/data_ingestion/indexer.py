"""Parsing downloaded acts and loading them into the search index."""

from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from src.data_ingestion.parser import ActInfo, Chunk, info_from_filename, parse_act
from src.database.store import LegalStore
from src.models.embedding import EmbeddingModel
from src.utils.config import CHUNK_MAX_CHARS, RAW_DATA_DIR
from src.utils.logger import setup_logger

logger = setup_logger("indexer")


def load_metadata(raw_dir: Path) -> dict[str, dict]:
    """Merge the API listings saved next to the acts into {act_id: metadata}."""
    metadata: dict[str, dict] = {}
    for path in sorted(raw_dir.glob("*_metadata.json")):
        for item in json.loads(path.read_text(encoding="utf-8")):
            metadata[f"{item['publisher']}_{item['year']}_{item['pos']}"] = item
    return metadata


def _parse_file(args: tuple[Path, dict, int]) -> tuple[ActInfo, list[Chunk], str]:
    path, meta, max_chars = args
    info = info_from_filename(path, {path.stem: meta})
    try:
        return info, parse_act(path.read_text(encoding="utf-8"), info, max_chars), ""
    except Exception as exc:  # one malformed act must not stop the whole run
        return info, [], f"{type(exc).__name__}: {exc}"


def index_files(
    store: LegalStore,
    embedder: EmbeddingModel,
    files: list[Path] | None = None,
    raw_dir: Path = RAW_DATA_DIR,
    max_chars: int = CHUNK_MAX_CHARS,
    group_size: int = 200,
) -> dict[str, int]:
    """Parse, embed and store acts. Safe to re-run: an act already indexed is replaced."""
    raw_dir = Path(raw_dir)
    files = sorted(raw_dir.glob("*_*_*.html")) if files is None else files
    metadata = load_metadata(raw_dir)
    jobs = [(p, metadata.get(p.stem, {}), max_chars) for p in files]
    logger.info("Parsing %d acts...", len(jobs))
    if len(jobs) > 50:
        with ProcessPoolExecutor() as pool:
            parsed = list(pool.map(_parse_file, jobs, chunksize=16))
    else:
        parsed = [_parse_file(job) for job in jobs]

    failed = 0
    for info, _, error in parsed:
        if error:
            failed += 1
            logger.warning("Skipping %s: %s", info.act_id, error)
    parsed = [(info, chunks) for info, chunks, error in parsed if not error and chunks]

    total = 0
    for start in range(0, len(parsed), group_size):
        group = parsed[start : start + group_size]
        chunks = [c for _, act_chunks in group for c in act_chunks]
        embeddings = embedder.encode([c.search_text for c in chunks])
        store.replace_acts([info for info, _ in group], chunks, embeddings)
        total += len(chunks)
        logger.info("Indexed %d/%d acts (%d chunks)", start + len(group), len(parsed), total)
    return {"acts": len(parsed), "chunks": total, "failed": failed}
