import json
from types import SimpleNamespace

import pandas as pd
import pytest

from flat_price_radar.agent import MAX_ROWS, Analyst, database, run_query
from flat_price_radar.agent_eval import Question, is_right, numbers


@pytest.fixture
def con(tmp_path):
    flats = pd.DataFrame(
        {
            "flat_id": [f"f{n}" for n in range(60)],
            "status": ["on offer"] * 55 + ["gone"] * 5,
            "price_per_m2": [15_000.0 + n for n in range(60)],
            "last_seen": pd.Timestamp("2026-12-11"),
        }
    )
    prices = pd.DataFrame({"flat_id": ["f0"], "price": [750_000.0]})
    radar = pd.DataFrame(
        {
            column: [None]
            for column in [
                "flat_id",
                "developer",
                "investment",
                "street",
                "postal_code",
                "unit_id",
                "area",
                "rooms",
                "floor",
                "listed_on",
                "price_per_m2",
                "price",
                "asking_per_m2",
                "valuation",
                "gap",
                "gap_in_site",
                "reason",
            ]
        }
    )
    paths = {name: tmp_path / f"{name}.parquet" for name in ["flats", "prices", "radar"]}
    for name, table in [("flats", flats), ("prices", prices), ("radar", radar)]:
        table.to_parquet(paths[name])
    return database(**paths)


def test_queries_answer_as_csv_and_say_when_rows_are_left_out(con):
    assert run_query(con, "SELECT count(*) AS n FROM flats WHERE status = 'on offer'") == "n\n55\n"
    shown = run_query(con, "SELECT flat_id FROM flats")
    assert shown.endswith(f"(the first {MAX_ROWS} of 60 rows)\n")


@pytest.mark.parametrize(
    "sql",
    [
        "DROP TABLE flats",
        "SELECT 1; DROP TABLE flats",
        "SET enable_external_access = true",
        "COPY flats TO 'leak.csv'",
    ],
)
def test_only_one_read_only_query_runs(con, sql):
    assert run_query(con, sql).startswith("Error: send exactly one read-only query")
    assert run_query(con, "SELECT count(*) AS n FROM flats") == "n\n60\n"


def test_queries_cant_read_files_and_errors_go_back_to_the_model(con):
    assert "Permission Error" in run_query(con, "SELECT * FROM read_csv('/etc/hosts')")
    assert run_query(con, "SELECT nothing FROM flats").startswith("Error: Binder Error")


class FakeClient:
    """Answers like the OpenAI client: first with a query to run, then with the answer."""

    def __init__(self, *replies):
        self.replies = iter(replies)
        self.requests = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, **request):
        self.requests.append(request)
        return next(self.replies)


def reply(content=None, sql=None):
    calls = None
    if sql:
        arguments = json.dumps({"sql": sql})
        calls = [SimpleNamespace(id="call_1", function=SimpleNamespace(arguments=arguments))]
    message = SimpleNamespace(content=content, tool_calls=calls)
    usage = SimpleNamespace(prompt_tokens=1_000, completion_tokens=100)
    return SimpleNamespace(choices=[SimpleNamespace(message=message)], usage=usage)


def test_analyst_runs_the_queries_the_model_asks_for_and_returns_its_answer(con):
    sql = "SELECT count(*) AS n FROM flats WHERE status = 'on offer'"
    client = FakeClient(reply(sql=sql), reply(content="55 flats are on offer."))
    analyst = Analyst(client, con)
    assert analyst.ask("How many flats are on offer?") == "55 flats are on offer."
    assert analyst.queries == [sql]
    assert client.requests[1]["messages"][-1] == {
        "role": "tool",
        "tool_call_id": "call_1",
        "content": "n\n55\n",
    }
    assert "the data runs to 2026-12-11" in client.requests[0]["messages"][0]["content"]
    assert analyst.spent == {"input": 2_000, "output": 200}


def test_answers_are_checked_by_their_numbers_or_names():
    assert numbers("8,025 flats at 14,800.5 zł per m² on 11 December") == [8025, 14800.5, 11]
    assert numbers("Najwyższa cena: 55 424,88 zł/m², 0,2 km od Rynku") == [55424.88, 0.2]
    assert numbers("In November 2026 510 homes left, 60.92 m² on average") == [2026, 510, 60.92]
    count = Question("How many?", "SELECT 1")
    assert is_right(count, "There are 8,025 flats on offer.", 8025)
    assert not is_right(count, "There are 8,026 flats on offer.", 8025)
    median = Question("What median?", "SELECT 1", tolerance=0.02)
    assert is_right(median, "The median is 14,950 zł per m².", 15_100.0)
    developer = Question("Which developer?", "SELECT 1", tolerance=None)
    assert is_right(developer, "Archicom has the most.", "Archicom Sp. z o.o.")
