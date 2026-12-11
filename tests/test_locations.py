import pandas as pd

from flat_price_radar.locations import investment_column, plain, rows_in_city

TEMPLATE_2026 = [
    "Miejscowość adresu siedziby albo głównego miejsca wykonywania działalności gospodarczej",
    "Miejscowość adresu lokalu, w którym jest prowadzona sprzedaż",
    "Miejscowość lokalizacji przedsięwzięcia deweloperskiego lub zadania inwestycyjnego",
    "Ulica lokalizacji przedsięwzięcia deweloperskiego lub zadania inwestycyjnego",
]


def test_plain_drops_case_and_polish_letters():
    assert plain("WROCŁAW") == "wroclaw"
    assert plain("Miejscowość") == "miejscowosc"


def test_the_investment_address_wins_over_the_seat_and_the_sales_office():
    assert investment_column(TEMPLATE_2026, "miejscowosc") == TEMPLATE_2026[2]
    assert investment_column(TEMPLATE_2026, "ulica") == TEMPLATE_2026[3]


def test_any_city_column_will_do_in_files_without_an_investment_address():
    assert investment_column(["Nr lokalu", "Miasto"], "miejscowosc", "miasto") == "Miasto"
    assert investment_column(["Nr lokalu", "Cena"], "miejscowosc", "miasto") is None


def test_rows_in_city_ignore_case_and_diacritics():
    table = pd.DataFrame(
        {
            TEMPLATE_2026[0]: ["Wrocław", "Wrocław", "Wrocław"],
            TEMPLATE_2026[2]: ["WROCŁAW", "Kąty Wrocławskie", "Wroclaw"],
        }
    )

    assert rows_in_city(table, "Wrocław").index.tolist() == [0, 2]


def test_files_that_dont_say_where_they_build_have_no_rows_in_any_city():
    assert rows_in_city(pd.DataFrame({"Cena": ["650000"]}), "Wrocław").empty
