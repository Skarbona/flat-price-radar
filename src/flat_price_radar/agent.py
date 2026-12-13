"""An agent that answers questions about Wrocław's new-flat market, with SQL on our data.

The model gets a tool to run queries. It decides which to run, reads their results, and runs
more until it can answer: the loop of tool calls from the course's autonomous planning agent.
"""

import json
import sys
from datetime import date
from pathlib import Path

import duckdb
import pandas as pd
from openai import OpenAI

from flat_price_radar import config
from flat_price_radar.llm_valuation import INPUT_PRICE, MAX_RETRIES, OUTPUT_PRICE
from flat_price_radar.mapping import MODEL

MAX_ROWS = 50
MAX_STEPS = 10
RADAR_COLUMNS = """flat_id, developer, investment, street, postal_code, unit_id, area, rooms,
    floor, listed_on, price_per_m2 AS listed_per_m2, price, asking_per_m2, valuation, gap,
    gap_in_site, reason"""

TABLES = """\
flats: every flat and house that developers offered in Wrocław since July 2025, one row each.
- flat_id, developer_id, developer, unit_id (the developer's number of the flat), first_unit_id
- property_type: 'flat' or 'house'
- investment: its name, given for only about a third of the flats; a developer and a street \
together tell investments apart better
- street, building_number, postal_code, latitude, longitude
- area in m², rooms, floor
- price, price_per_m2: the latest asking price in zł, and per m²
- first_price: the asking price when first seen; price_changes: how many times it changed
- first_seen, last_seen: the first and the last day the flat was in a published price list
- gone_on: the first day a newer list of its developer didn't have it
- status: 'on offer', 'gone' (sold or withdrawn) or 'not updated' (its developer stopped \
publishing)

prices: the history of each flat's asking price, one row per period of one price.
- flat_id, valid_from, valid_to, price, price_per_m2

radar: the flats on offer that were listed since October 2025, with what they should cost.
- flat_id, developer, investment, street, postal_code, unit_id, area, rooms, floor, listed_on
- listed_per_m2: the asking price per m² when listed; price, asking_per_m2: the asking price now
- valuation: what the flat should cost per m², by the radar's models, when it was listed
- gap: asking_per_m2 / valuation - 1, so -0.2 is 20% below the valuation
- gap_in_site: the gap against the median gap of the flat's investment
- reason: the LLM's one-sentence reason for its part of the valuation"""

SYSTEM_PROMPT = """\
You answer questions about the market of new flats in Wrocław, from the asking prices that \
developers publish every day on dane.gov.pl. Today is {today}; the data runs to {latest}.

Find every number with the query tool, in DuckDB SQL, and never guess one. The tables:

{tables}

Answer in the language the question is written in, even when the data is in Polish: English \
for a question in English, Polish for one in Polish. Answer briefly, with the numbers that \
matter, and say what you counted. Mention what the data can't tell when it matters: these are \
asking prices, not the prices flats sell for."""

QUERY_TOOL = {
    "type": "function",
    "function": {
        "name": "query",
        "description": (
            "Run one read-only DuckDB query, a SELECT or a WITH, on the tables flats, prices "
            f"and radar, and get up to {MAX_ROWS} rows of its result back as CSV."
        ),
        "parameters": {
            "type": "object",
            "properties": {"sql": {"type": "string", "description": "The query"}},
            "required": ["sql"],
            "additionalProperties": False,
        },
        "strict": True,
    },
}


def database(
    flats: Path = config.FLATS_PATH,
    prices: Path = config.PRICES_PATH,
    radar: Path = config.RADAR_PATH,
) -> duckdb.DuckDBPyConnection:
    """An in-memory copy of our tables, which queries can read and nothing else."""
    con = duckdb.connect()
    con.execute("CREATE TABLE flats AS SELECT * FROM read_parquet(?)", [str(flats)])
    con.execute("CREATE TABLE prices AS SELECT * FROM read_parquet(?)", [str(prices)])
    con.execute(f"CREATE TABLE radar AS SELECT {RADAR_COLUMNS} FROM read_parquet(?)", [str(radar)])
    # From now on no query can read or write a file, and no query can switch that back on.
    con.execute("SET enable_external_access = false")
    con.execute("SET lock_configuration = true")
    return con


def run_query(con: duckdb.DuckDBPyConnection, sql: str) -> str:
    """The query's result as CSV, or the error, for the model to correct its query."""
    try:
        statements = duckdb.extract_statements(sql)
    except duckdb.Error as error:
        return f"Error: {error}"
    if len(statements) != 1 or statements[0].type != duckdb.StatementType.SELECT:
        return "Error: send exactly one read-only query, a SELECT or a WITH."
    try:
        result = con.execute(sql).fetch_df()
    except duckdb.Error as error:
        return f"Error: {error}"
    shown = result.head(MAX_ROWS).to_csv(index=False, float_format="%.10g")
    if len(result) > MAX_ROWS:
        shown += f"(the first {MAX_ROWS} of {len(result):,} rows)\n"
    return shown


class Analyst:
    """Answers questions about the market, querying our data as it needs to.

    It keeps the queries it ran and the tokens it spent, to show how it found an answer and
    what that cost.
    """

    def __init__(self, client: OpenAI | None = None, con: duckdb.DuckDBPyConnection | None = None):
        self.client = client or OpenAI(max_retries=MAX_RETRIES)
        self.con = con or database()
        latest = self.con.execute("SELECT max(last_seen) FROM flats").fetchone()[0]
        self.system_prompt = SYSTEM_PROMPT.format(
            today=date.today(), latest=pd.Timestamp(latest).date(), tables=TABLES
        )
        self.queries: list[str] = []
        self.spent = {"input": 0, "output": 0}

    @property
    def cost(self) -> float:
        return self.spent["input"] * INPUT_PRICE + self.spent["output"] * OUTPUT_PRICE

    def ask(self, question: str, history: list[dict] | None = None) -> str:
        """The answer to a question, after as many queries as the model wants, up to a limit."""
        messages = [
            {"role": "system", "content": self.system_prompt},
            *(history or []),
            {"role": "user", "content": question},
        ]
        for _ in range(MAX_STEPS):
            # The model takes tools in Chat Completions only when it doesn't reason first.
            response = self.client.chat.completions.create(
                model=MODEL, messages=messages, tools=[QUERY_TOOL], reasoning_effort="none"
            )
            self.spent["input"] += response.usage.prompt_tokens
            self.spent["output"] += response.usage.completion_tokens
            message = response.choices[0].message
            if not message.tool_calls:
                return message.content
            messages.append(message)
            for call in message.tool_calls:
                sql = json.loads(call.function.arguments)["sql"]
                self.queries.append(sql)
                result = run_query(self.con, sql)
                messages.append({"role": "tool", "tool_call_id": call.id, "content": result})
        return f"I couldn't find the answer in {MAX_STEPS} steps."


def main() -> None:
    config.setup_logging()
    question = " ".join(sys.argv[1:]) or "How many flats are on offer now?"
    analyst = Analyst()
    answer = analyst.ask(question)
    for sql in analyst.queries:
        print(f"-- query\n{sql}\n")
    print(answer)
    print(f"\n({len(analyst.queries)} queries, about ${analyst.cost:.4f})")
