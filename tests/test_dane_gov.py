import httpx
import pytest

from flat_price_radar.dane_gov import DaneGovClient


def fake_api(item_ids: list[int], calls: list[str]) -> httpx.MockTransport:
    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(str(request.url))
        after = int(request.url.params["id[gt]"])
        per_page = int(request.url.params["per_page"])
        page = [{"id": str(item_id)} for item_id in item_ids if item_id > after][:per_page]
        return httpx.Response(200, json={"data": page})

    return httpx.MockTransport(handler)


def test_iter_datasets_pages_by_id_until_a_short_page(tmp_path):
    calls = []
    client = DaneGovClient(cache_dir=tmp_path, per_page=2, transport=fake_api([1, 2, 3], calls))

    ids = [int(item["id"]) for item in client.iter_datasets()]

    assert ids == [1, 2, 3]
    assert len(calls) == 2


def test_full_pages_come_from_cache_but_the_last_page_is_fetched_again(tmp_path):
    calls = []
    transport = fake_api([1, 2, 3], calls)

    for _ in range(2):
        client = DaneGovClient(cache_dir=tmp_path, per_page=2, transport=transport)
        list(client.iter_datasets())

    assert len(calls) == 3


def test_resource_listings_are_never_cached(tmp_path):
    calls = []
    transport = fake_api([1, 2, 3], calls)

    for _ in range(2):
        client = DaneGovClient(cache_dir=tmp_path, per_page=2, transport=transport)
        list(client.iter_resources("2026-12-03"))

    assert len(calls) == 4


def test_paging_stops_when_the_api_ignores_the_id_filter(tmp_path):
    first_page = {"data": [{"id": "1"}, {"id": "2"}]}
    transport = httpx.MockTransport(lambda request: httpx.Response(200, json=first_page))
    client = DaneGovClient(cache_dir=tmp_path, per_page=2, transport=transport)

    with pytest.raises(RuntimeError, match="ignored id"):
        list(client.iter_datasets())


def test_get_retries_server_errors(tmp_path):
    responses = iter([httpx.Response(503), httpx.Response(200, json={"ok": True})])
    transport = httpx.MockTransport(lambda request: next(responses))
    client = DaneGovClient(cache_dir=tmp_path, backoff_seconds=0, transport=transport)

    assert client.get("/anything").json() == {"ok": True}
