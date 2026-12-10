import pandas as pd

from flat_price_radar.catalog import catalog_row, institution_id_of, is_price_list, plain_text

DATASET = {
    "id": "44381",
    "attributes": {
        "title": "Ceny ofertowe",
        "notes": "<p>Ceny &amp; metraże</p>",
        "source": {"type": "xml"},
        "formats": ["csv", "xlsx"],
    },
    "relationships": {"institution": {"data": {"id": "3514", "type": "institution"}}},
}
INSTITUTION = {"id": "3514", "attributes": {"title": "ROBYG", "city": "Warszawa"}}


def test_catalog_row_flattens_dataset_and_publisher():
    row = catalog_row(DATASET, INSTITUTION)

    assert row["dataset_id"] == 44381
    assert row["notes"] == "Ceny & metraże"
    assert row["formats"] == "csv,xlsx"
    assert row["source_type"] == "xml"
    assert row["institution_id"] == 3514
    assert row["institution_city"] == "Warszawa"


def test_datasets_without_harvest_source_are_manual():
    row = catalog_row({"id": "1", "attributes": {"title": "Bawarski Zakątek"}}, None)

    assert row["source_type"] == "manual"
    assert row["institution"] is None


def test_institution_id_comes_from_the_relationship():
    assert institution_id_of(DATASET) == "3514"
    assert institution_id_of({"relationships": {"institution": {"data": None}}}) is None


def test_price_lists_are_found_by_publisher_type_title_or_legal_basis():
    catalog = pd.DataFrame(
        {
            "institution_type": ["developer", "private", "private", "state"],
            "title": ["Bawarski Zakątek", "Ceny ofertowe mieszkań", "Raport", "Dane wyborcze"],
            "notes": ["", "", "Zgodnie z art. 19b. ust. 1 ustawy", "Wyniki wyborów"],
        }
    )

    assert is_price_list(catalog).tolist() == [True, True, True, False]


def test_plain_text_strips_html_and_extra_whitespace():
    assert plain_text("<p>Ceny &amp;  metraże</p>\n") == "Ceny & metraże"
    assert plain_text(None) == ""
