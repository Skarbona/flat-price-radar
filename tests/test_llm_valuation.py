from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from openai import OpenAIError

from flat_price_radar.llm_valuation import LlmValuer, Valuation, prompts
from flat_price_radar.names import short_name


def flat(flat_id, site, latitude, longitude, price_per_m2=10_000.0, **values) -> dict:
    developer_id = site.split("/")[0]
    return {
        "flat_id": flat_id,
        "developer": f"Developer {developer_id} Sp. z o.o.",
        "investment": None,
        "site": site,
        "street": f"Street {site[-1].upper()} 1",
        "postal_code": "50-001",
        "latitude": latitude,
        "longitude": longitude,
        "area": 50.0,
        "rooms": pd.NA,
        "floor": pd.NA,
        "listed_on": pd.Timestamp("2026-01-15"),
        "price_per_m2": price_per_m2,
    } | values


@pytest.fixture
def train() -> pd.DataFrame:
    return pd.DataFrame(
        [
            flat("a1", "1/a", 51.10, 17.00, 10_000.0, area=48.0, rooms=2, floor=1),
            flat("a2", "1/a", 51.10, 17.00, 12_000.0, area=75.0),
            flat("b1", "2/b", 51.11, 17.01, 20_000.0),
            flat("c1", "3/c", 51.30, 17.30, 30_000.0, postal_code="53-000"),
        ]
    )


@pytest.fixture
def test() -> pd.DataFrame:
    listed = {"listed_on": pd.Timestamp("2026-03-02")}
    return pd.DataFrame(
        [
            flat("a3", "1/a", 51.10, 17.00, area=50.0, rooms=2, **listed),
            flat("x1", "9/x", np.nan, np.nan, **listed),
        ]
    )


@pytest.mark.parametrize(
    ("developer", "short"),
    [
        ("ATAL Spółka Akcyjna", "ATAL"),
        ("Rafin Developer sp. z o.o. – sp. k.", "Rafin Developer"),
        (
            "ARCHICOM NIERUCHOMOŚCI JN2 SPÓŁKA Z OGRANICZONĄ ODPOWIEDZIALNOŚCIĄ",
            "ARCHICOM NIERUCHOMOŚCI JN2",
        ),
        ('"Osiedle malownicze spółka z o.o."', "Osiedle malownicze"),
        (
            "Lokum Deweloper Fundusz Inwestycyjny Zamknięty",
            "Lokum Deweloper Fundusz Inwestycyjny Zamknięty",
        ),
    ],
)
def test_short_name_drops_the_legal_form(developer, short):
    assert short_name(developer) == short


def test_prompt_of_a_flat_on_a_known_site(train, test):
    prompt = prompts(train, test)[0]
    assert prompt.startswith("The flat, listed on 2026-03-02:\n- developer: Developer 1\n")
    assert "- 50 m², 2 rooms\n" in prompt
    assert "The same investment: 2 flats listed in 2026-01" in prompt
    # The most similar flat by area comes first.
    assert prompt.index("48 m², 2 rooms, floor 1: 10,000 zł") < prompt.index("75 m²: 12,000 zł")
    others = prompt.split("The nearest other investments:\n")[1]
    assert others.startswith("- 1.3 km: Developer 2, Street B 1; 1 flats listed in 2026-01")
    assert "Developer 1," not in others


def test_prompt_of_a_flat_without_coordinates_on_a_new_site(train, test):
    prompt = prompts(train, test)[1]
    assert "- location" not in prompt and "The same investment" not in prompt
    assert "Other investments with the same postal code:\n- Developer 1, Street A 1;" in prompt
    assert "Developer 3" not in prompt


class FakeClient:
    """Answers like the OpenAI client: 12,000 zł per m² on a known site, 15,000 elsewhere."""

    def __init__(self, error: Exception | None = None):
        self.calls = 0
        self.error = error
        self.chat = SimpleNamespace(completions=SimpleNamespace(parse=self.parse))

    def parse(self, **request):
        self.calls += 1
        if self.error:
            raise self.error
        known = "The same investment" in request["messages"][1]["content"]
        valuation = Valuation(
            reason="Like its neighbours.", price_per_m2=12_000 if known else 15_000
        )
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(parsed=valuation))],
            usage=SimpleNamespace(prompt_tokens=100, completion_tokens=20),
        )


def test_valuer_pays_for_each_prompt_once(train, test, tmp_path):
    cache = tmp_path / "cache.jsonl"
    client = FakeClient()
    valuer = LlmValuer(client, cache, workers=2)
    assert valuer(train, test).tolist() == [12_000, 15_000]
    assert valuer.spent == {"calls": 2, "input": 200, "output": 40}
    assert valuer.answers["a3"]["reason"] == "Like its neighbours."
    # A new valuer reads the answers back from the file instead of asking again, even when a
    # stopped run left a line cut off.
    with cache.open("a") as file:
        file.write('{"key": "cut')
    again = LlmValuer(client, cache, workers=2)
    assert again(train, test).tolist() == [12_000, 15_000]
    assert client.calls == 2 and again.spent["calls"] == 0


def test_valuer_keeps_each_flats_first_answer_when_its_prompt_changes(train, test, tmp_path):
    cache, kept = tmp_path / "cache.jsonl", tmp_path / "kept.json"
    client = FakeClient()
    valuer = LlmValuer(client, cache, workers=2, kept_path=kept)
    assert valuer(train, test).tolist() == [12_000, 15_000]
    valuer.save_kept()
    # A later file moves the flat on a known site a little, which changes its prompt.
    moved = test.assign(latitude=test["latitude"] + 0.01)
    again = LlmValuer(client, cache, workers=2, kept_path=kept)
    assert again(train, moved).tolist() == [12_000, 15_000]
    assert client.calls == 2
    # Without kept answers, as in the notebooks, the changed prompt is asked anew.
    LlmValuer(client, cache, workers=2)(train, moved)
    assert client.calls == 3


def test_valuer_leaves_failed_calls_unpaid_and_unanswered(train, test, tmp_path):
    valuer = LlmValuer(FakeClient(OpenAIError("quota")), tmp_path / "cache.jsonl", workers=2)
    assert np.isnan(valuer(train, test)).all()
    assert valuer.failed == 2 and valuer.spent["calls"] == 0
    assert not (tmp_path / "cache.jsonl").exists()
