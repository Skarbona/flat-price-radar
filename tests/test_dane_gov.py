import httpx

from flat_price_radar.dane_gov import DaneGovClient

INSTITUTION = {"id": "7", "type": "institution", "attributes": {"city": "Wrocław"}}


def dataset(dataset_id: int) -> dict:
    return {
        "id": str(dataset_id),
        "type": "dataset",
        "attributes": {"title": f"Ceny ofertowe {dataset_id}"},
        "relationships": {"institution": {"data": {"id": "7", "type": "institution"}}},
    }


def fake_api(datasets: list[dict], calls: list[str]) -> httpx.MockTransport:
    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(str(request.url))
        after = int(request.url.params["id[gt]"])
        per_page = int(request.url.params["per_page"])
        page = [item for item in datasets if int(item["id"]) > after][:per_page]
        return httpx.Response(200, json={"data": page, "included": [INSTITUTION]})

    return httpx.MockTransport(handler)


def test_iter_datasets_pages_by_id_and_joins_institutions(tmp_path):
    calls = []
    transport = fake_api([dataset(1), dataset(2), dataset(3)], calls)
    client = DaneGovClient(cache_dir=tmp_path, per_page=2, transport=transport)

    results = list(client.iter_datasets("Ceny ofertowe"))

    assert [int(item["id"]) for item, _ in results] == [1, 2, 3]
    assert all(institution["attributes"]["city"] == "Wrocław" for _, institution in results)
    assert len(calls) == 2


def test_full_pages_come_from_cache_but_the_last_page_is_fetched_again(tmp_path):
    calls = []
    transport = fake_api([dataset(1), dataset(2), dataset(3)], calls)

    for _ in range(2):
        client = DaneGovClient(cache_dir=tmp_path, per_page=2, transport=transport)
        list(client.iter_datasets("Ceny ofertowe"))

    assert len(calls) == 3


def test_get_retries_server_errors(tmp_path):
    responses = iter([httpx.Response(503), httpx.Response(200, json={"ok": True})])
    transport = httpx.MockTransport(lambda request: next(responses))
    client = DaneGovClient(cache_dir=tmp_path, backoff_seconds=0, transport=transport)

    assert client.get("/anything").json() == {"ok": True}
