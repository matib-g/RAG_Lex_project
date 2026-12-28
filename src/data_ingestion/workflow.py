"""Incremental update: list acts, download the missing ones, index them."""

from __future__ import annotations

from src.data_ingestion.downloader import SejmDownloader
from src.data_ingestion.indexer import index_files
from src.data_ingestion.parser import info_from_filename
from src.database.store import LegalStore
from src.models.embedding import EmbeddingModel
from src.utils.logger import setup_logger

logger = setup_logger("workflow")


def run_update(
    store: LegalStore,
    embedder: EmbeddingModel,
    publisher: str,
    year: int,
    limit: int | None = None,
    downloader: SejmDownloader | None = None,
) -> dict[str, int]:
    """Bring one journal year up to date. Also refreshes the legal status of indexed acts."""
    downloader = downloader or SejmDownloader()
    items = downloader.list_acts(publisher, year)
    metadata = {downloader.path_for(i).stem: i for i in items}
    store.update_metadata(info_from_filename(downloader.path_for(i), metadata) for i in items)

    missing = downloader.missing(items)
    logger.info("%s/%s: %d acts listed, %d missing locally", publisher, year, len(items), len(missing))
    saved = downloader.download(missing[:limit])
    if not saved:
        return {"listed": len(items), "downloaded": 0, "acts": 0, "chunks": 0, "failed": 0}
    return {"listed": len(items), "downloaded": len(saved), **index_files(store, embedder, saved, downloader.save_dir)}
