import json

import requests

from src.data_ingestion.downloader import SejmDownloader
from src.data_ingestion.workflow import run_update
from tests.conftest import LABOUR_CODE, FakeEmbedder


class FakeResponse:
    def __init__(self, payload=None, content=b"", status=200):
        self._payload, self.content, self.status = payload, content, status

    def raise_for_status(self):
        if self.status >= 400:
            raise requests.HTTPError(str(self.status))

    def json(self):
        return self._payload


class FakeSession:
    """Three acts served in pages of two; the text of act 3 is unavailable."""

    acts = [
        {"publisher": "DU", "year": 2020, "pos": pos, "title": f"Akt {pos}", "status": "obowiązujący", "textHTML": True}
        for pos in (1, 2, 3)
    ]

    def get(self, url, params=None, **_):
        if url.endswith("text.html"):
            return FakeResponse(status=404) if "/3/" in url else FakeResponse(content=LABOUR_CODE.encode())
        page = self.acts[params["offset"] : params["offset"] + 2]
        return FakeResponse({"items": page, "totalCount": len(self.acts)})


def make_downloader(path):
    downloader = SejmDownloader(path, delay=0)
    downloader.session = FakeSession()
    return downloader


def test_list_acts_follows_pages_and_saves_metadata(tmp_path):
    assert len(make_downloader(tmp_path).list_acts("DU", 2020)) == 3
    assert len(json.loads((tmp_path / "DU_2020_metadata.json").read_text())) == 3


def test_update_downloads_missing_acts_and_indexes_them(tmp_path, store):
    downloader = make_downloader(tmp_path)
    downloader.path_for({"publisher": "DU", "year": 2020, "pos": 1}).write_text("jest")
    result = run_update(store, FakeEmbedder(), "DU", 2020, downloader=downloader)
    assert (result["listed"], result["downloaded"], result["acts"]) == (3, 1, 1)
    assert store.stats()["acts"] == 3
    assert not list(tmp_path.glob("*.part"))
