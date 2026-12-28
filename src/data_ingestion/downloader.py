"""Client of the Sejm ELI API (https://api.sejm.gov.pl/eli)."""

from __future__ import annotations

import json
import time
from pathlib import Path

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from src.utils.config import RAW_DATA_DIR, SEJM_API_URL
from src.utils.logger import setup_logger

logger = setup_logger("downloader")

_METADATA_FIELDS = ("publisher", "year", "pos", "ELI", "title", "type", "status", "promulgation", "textHTML", "textPDF")


class SejmDownloader:
    def __init__(self, save_dir: str | Path = RAW_DATA_DIR, base_url: str = SEJM_API_URL, delay: float = 0.1):
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        self.base_url = base_url
        self.delay = delay
        self.session = requests.Session()
        retry = Retry(total=4, backoff_factor=1, status_forcelist=(429, 500, 502, 503, 504))
        self.session.mount("https://", HTTPAdapter(max_retries=retry))

    def list_acts(self, publisher: str, year: int, page_size: int = 500) -> list[dict]:
        """List all acts of a year and save their metadata next to the texts."""
        items: list[dict] = []
        while True:
            response = self.session.get(
                f"{self.base_url}/{publisher}/{year}",
                params={"limit": page_size, "offset": len(items)},
                headers={"Accept": "application/json"},
                timeout=60,
            )
            response.raise_for_status()
            payload = response.json()
            page = payload.get("items") or []
            items += page
            if not page or len(items) >= payload.get("totalCount", 0):
                break
        slim = [{k: item.get(k) for k in _METADATA_FIELDS} for item in items]
        path = self.save_dir / f"{publisher}_{year}_metadata.json"
        path.write_text(json.dumps(slim, ensure_ascii=False, indent=1), encoding="utf-8")
        return slim

    def path_for(self, item: dict) -> Path:
        return self.save_dir / f"{item['publisher']}_{item['year']}_{item['pos']}.html"

    def missing(self, items: list[dict]) -> list[dict]:
        """Acts available as HTML that are not on disk yet. PDF-only acts are not supported."""
        return [i for i in items if i.get("textHTML") and not self.path_for(i).exists()]

    def download(self, items: list[dict]) -> list[Path]:
        """Download the given acts; a failure of one act does not stop the others."""
        saved: list[Path] = []
        for number, item in enumerate(items, start=1):
            url = f"{self.base_url}/{item['publisher']}/{item['year']}/{item['pos']}/text.html"
            try:
                response = self.session.get(url, headers={"Accept": "text/html"}, timeout=60)
                response.raise_for_status()
            except requests.RequestException as exc:
                logger.error("Failed to download %s: %s", url, exc)
                continue
            path = self.path_for(item)
            # Write and rename, so an interrupted run never leaves a truncated act behind.
            tmp = path.with_suffix(".part")
            tmp.write_bytes(response.content)
            tmp.replace(path)
            saved.append(path)
            if number % 50 == 0:
                logger.info("Downloaded %d/%d", number, len(items))
            time.sleep(self.delay)
        logger.info("Downloaded %d of %d acts", len(saved), len(items))
        return saved
