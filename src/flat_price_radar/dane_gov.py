"""Client for the dane.gov.pl API (https://api.dane.gov.pl/doc)."""

import gzip
import hashlib
import json
import logging
import time
from collections.abc import Iterator
from pathlib import Path

import httpx

from flat_price_radar import config

log = logging.getLogger(__name__)

RETRYABLE_STATUSES = {429, 500, 502, 503, 504}
MAX_ATTEMPTS = 5


class DaneGovClient:
    """Retrying client that caches full result pages on disk, so interrupted runs resume quickly."""

    def __init__(
        self,
        cache_dir: Path = config.CACHE_DIR / "dane_gov",
        per_page: int = 100,
        backoff_seconds: float = 5.0,
        transport: httpx.BaseTransport | None = None,
    ):
        self.cache_dir = cache_dir
        self.per_page = per_page
        self.backoff_seconds = backoff_seconds
        self._http = httpx.Client(
            base_url=config.DANE_GOV_API_URL,
            headers={"User-Agent": config.USER_AGENT, "Accept": "application/json"},
            timeout=httpx.Timeout(150, connect=15),
            follow_redirects=True,
            transport=transport,
        )

    def get(self, url: str, params: dict | None = None) -> httpx.Response:
        problem = ""
        for attempt in range(MAX_ATTEMPTS):
            if attempt:
                delay = self.backoff_seconds * 2 ** (attempt - 1)
                log.warning("GET %s: %s, retry %d in %.0f s", url, problem, attempt, delay)
                time.sleep(delay)
            try:
                response = self._http.get(url, params=params)
            except httpx.TransportError as error:
                problem = repr(error)
                continue
            if response.status_code in RETRYABLE_STATUSES:
                problem = f"HTTP {response.status_code}"
                continue
            response.raise_for_status()
            return response
        raise RuntimeError(f"GET {url} failed {MAX_ATTEMPTS} times, last error: {problem}")

    def download(self, url: str) -> bytes:
        """Fetch a file in one attempt. Broken certificates or dead domains won't heal on retry."""
        # Some developer servers answer 406 to the JSON-only Accept header we send to the API.
        response = self._http.get(url, headers={"Accept": "*/*"})
        response.raise_for_status()
        return response.content

    # Title filters and include=institution make the API answer in minutes instead of seconds,
    # so we list everything with plain queries and filter and join locally.
    def iter_datasets(self) -> Iterator[dict]:
        """Yield every dataset on the portal."""
        for page in self._iter_pages("/datasets", {}):
            yield from page["data"]

    def iter_institutions(self) -> Iterator[dict]:
        """Yield every publisher on the portal: public bodies and developers alike."""
        for page in self._iter_pages("/institutions", {}):
            yield from page["data"]

    def iter_dataset_resources(self, dataset_id: int) -> Iterator[dict]:
        """Yield every file ever published in a dataset, oldest first."""
        for page in self._iter_pages(f"/datasets/{dataset_id}/resources", {}):
            yield from page["data"]

    def iter_resources(self, created_since: str) -> Iterator[dict]:
        """Yield every file published on the portal since the given ISO date or datetime."""
        # The window moves every day, so cached pages would never be read again.
        params = {"created[gte]": created_since}
        for page in self._iter_pages("/resources", params, use_cache=False):
            yield from page["data"]

    def iter_resources_after(self, resource_id: int) -> Iterator[dict]:
        """Yield every file published on the portal after the given one, oldest first."""
        for page in self._iter_pages("/resources", {}, use_cache=False, after_id=resource_id):
            yield from page["data"]

    def _iter_pages(
        self, path: str, params: dict, use_cache: bool = True, after_id: int = 0
    ) -> Iterator[dict]:
        # The API stops at page 100, so we page by id ("after the last id seen") instead.
        last_id = after_id
        while True:
            page_params = {**params, "sort": "id", "per_page": self.per_page, "id[gt]": last_id}
            if use_cache:
                page = self._get_page(path, page_params)
            else:
                page = self.get(path, page_params).json()
            yield page
            if len(page["data"]) < self.per_page:
                return
            page_last_id = int(page["data"][-1]["id"])
            if page_last_id <= last_id:
                raise RuntimeError(f"GET {path} ignored id[gt]={last_id}, stopping to avoid a loop")
            last_id = page_last_id

    def _get_page(self, path: str, params: dict) -> dict:
        cache_file = self.cache_dir / path.strip("/") / f"{_cache_key(path, params)}.json.gz"
        if cache_file.exists():
            return json.loads(gzip.decompress(cache_file.read_bytes()))
        page = self.get(path, params).json()
        # The last page is never cached: it keeps growing as new items are published.
        if len(page["data"]) == self.per_page:
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            # A page of 100 verbose JSON items weighs about 250 KB; gzip shrinks it 17 times.
            cache_file.write_bytes(gzip.compress(json.dumps(page, ensure_ascii=False).encode()))
        return page


def _cache_key(path: str, params: dict) -> str:
    query = "&".join(f"{key}={params[key]}" for key in sorted(params))
    return hashlib.sha256(f"{path}?{query}".encode()).hexdigest()[:24]
