from flat_price_radar.mapping import ColumnMapping, layout_prompt, resolve

NAMES = ["Nr lokalu", "Cena [zł]", "Uwagi"]


def test_the_prompt_numbers_the_columns_and_shows_distinct_examples():
    prompt = layout_prompt(NAMES, [["A1", "500000", ""], ["A2", "500000", ""]])

    assert "0. Nr lokalu: A1 | A2\n" in prompt
    assert "1. Cena [zł]: 500000\n" in prompt
    assert "2. Uwagi: (empty)" in prompt


def test_column_numbers_become_names_and_impossible_numbers_become_none():
    no_columns = dict.fromkeys(ColumnMapping.model_fields)
    mapping = ColumnMapping(**no_columns | {"unit_id": 0, "price": 1, "street": 7})

    columns = resolve(mapping, NAMES)

    assert columns["unit_id"] == "Nr lokalu"
    assert columns["price"] == "Cena [zł]"
    assert columns["street"] is None
    assert columns["area"] is None
