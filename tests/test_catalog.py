from flat_price_radar.catalog import catalog_row


def test_catalog_row_flattens_dataset_and_developer():
    attributes = {"title": "Ceny ofertowe", "source": {"type": "xml"}, "formats": ["csv", "xlsx"]}
    dataset = {"id": "44381", "attributes": attributes}
    institution = {"id": "3514", "attributes": {"title": "ROBYG", "city": "Warszawa"}}

    row = catalog_row(dataset, institution)

    assert row["dataset_id"] == 44381
    assert row["formats"] == "csv,xlsx"
    assert row["source_type"] == "xml"
    assert row["developer_id"] == 3514
    assert row["developer_city"] == "Warszawa"


def test_datasets_without_harvest_source_are_manual():
    row = catalog_row({"id": "1", "attributes": {"title": "Ceny ofertowe", "source": None}}, None)

    assert row["source_type"] == "manual"
    assert row["developer"] is None
