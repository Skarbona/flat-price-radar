import io
import json
import zipfile

import openpyxl
import pytest

from flat_price_radar.readers import UnreadableFile, read_price_file, sniff_format


def xlsx_bytes(rows: list[list]) -> bytes:
    workbook = openpyxl.Workbook()
    for row in rows:
        workbook.active.append(row)
    buffer = io.BytesIO()
    workbook.save(buffer)
    return buffer.getvalue()


def zip_bytes(files: dict[str, str]) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name, text in files.items():
            archive.writestr(name, text)
    return buffer.getvalue()


def test_sniff_format_trusts_the_content_not_the_declared_format():
    assert sniff_format(xlsx_bytes([["Cena"]])) == "xlsx"
    assert (
        sniff_format(zip_bytes({"mimetype": "application/vnd.oasis.opendocument.spreadsheet"}))
        == "ods"
    )
    assert sniff_format(zip_bytes({"word/document.xml": "<w:document/>"})) == "zip"
    assert sniff_format(b"%PDF-1.7") == "pdf"
    assert sniff_format('\ufeff{"oferty_sprzedazy": []}'.encode()) == "json"
    assert sniff_format(b'<?xml version="1.0"?><root/>') == "xml"
    assert sniff_format(b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR") == "binary"
    assert sniff_format(b" \n") == "empty"
    assert sniff_format("Miejscowość;Cena\n".encode()) == "csv"


def test_csv_with_a_bom_and_a_semicolon_at_the_end_of_every_line():
    table = read_price_file("\ufeffMiejscowość;Cena;\nWrocław;650000;\n".encode())

    assert list(table.columns) == ["Miejscowość", "Cena"]
    assert table.values.tolist() == [["Wrocław", "650000"]]


@pytest.mark.parametrize("delimiter", [";", ",", "\t"])
def test_csv_delimiter_is_detected(delimiter):
    content = f"Miejscowość{delimiter}Ulica{delimiter}Cena\nWrocław{delimiter}Prosta{delimiter}1\n"

    assert read_price_file(content.encode()).shape == (1, 3)


def test_csv_saved_in_the_polish_windows_code_page():
    table = read_price_file("Miejscowość;Cena\nWrocław;650000\n".encode("cp1250"))

    assert table.loc[0, "Miejscowość"] == "Wrocław"


def test_xlsx_with_a_title_above_the_header():
    rows = [
        ["Ceny ofertowe mieszkań"],
        [],
        ["Miejscowość", "Ulica", "Metraż", "Cena"],
        ["Wrocław", "Prosta", 54.5, 650000],
    ]

    table = read_price_file(xlsx_bytes(rows))

    assert list(table.columns) == ["Miejscowość", "Ulica", "Metraż", "Cena"]
    assert table.values.tolist() == [["Wrocław", "Prosta", "54.5", "650000"]]


def test_json_records_inside_a_wrapper_object():
    offers = {"oferty_sprzedazy": [{"miejscowosc": "Wrocław", "cena": 650000, "uwagi": None}]}

    table = read_price_file(json.dumps(offers).encode())

    assert table.to_dict("records") == [{"miejscowosc": "Wrocław", "cena": "650000", "uwagi": ""}]


def test_repeated_header_names_are_numbered():
    table = read_price_file(b"Cena;Cena;Cena\n1;2;3\n")

    assert list(table.columns) == ["Cena", "Cena (2)", "Cena (3)"]


def test_formats_without_a_reader_raise_unreadable_file():
    with pytest.raises(UnreadableFile, match="pdf"):
        read_price_file(b"%PDF-1.7")


def test_a_broken_spreadsheet_raises_unreadable_file():
    with pytest.raises(UnreadableFile, match="broken xlsx"):
        read_price_file(zip_bytes({"xl/workbook.xml": "not really a workbook"}))
