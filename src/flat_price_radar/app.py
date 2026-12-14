"""The web app: the radar, a map of the investments, each flat's price history, the weekly
report, and a chat with the agent.

It runs on a Hugging Face Space from the published dataset, and on this machine from the
local copy of it.
"""

import os
from collections import Counter
from datetime import date
from pathlib import Path

import gradio as gr
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from huggingface_hub import hf_hub_download
from openai import OpenAI

from flat_price_radar import config
from flat_price_radar.agent import Analyst, database
from flat_price_radar.llm import MAX_RETRIES
from flat_price_radar.names import short_name
from flat_price_radar.valuation import NOTABLE_GAP

FILES = {
    "flats": "flats.parquet",
    "prices": "prices.parquet",
    "radar": "radar.parquet",
    "report": "report.md",
}
SIZES = {
    "any size": (0, 1_000),
    "under 40 m²": (0, 40),
    "40 to 60 m²": (40, 60),
    "60 to 80 m²": (60, 80),
    "80 m² and more": (80, 1_000),
}
SHOWN = 200
FOUND = 50
# Every question is a paid call to the LLM, so each visit and each day get only so many.
QUESTIONS_PER_VISIT = 10
QUESTIONS_PER_DAY = 300
# The past turns of a chat that go with a new question.
TURNS_KEPT = 6
WROCLAW = {"lat": 51.11, "lon": 17.03}
# Gradio's tables use a large monospace font, too wide for ten columns.
CSS = """
.compact table, .compact th, .compact td, .compact td * {
    font-family: var(--font) !important;
    font-size: 0.85rem !important;
}
"""
EXAMPLES = [
    "How many flats are on offer now, and at what median price per m²?",
    "Which investments cut their prices the most in the last 30 days?",
    "Które mieszkania są najbardziej poniżej wyceny radaru?",
]

RADAR_HELP = """\
For every flat listed since October 2025, two models said what it should cost when it was \
listed: an LLM given the prices of similar flats nearby, and XGBoost. The radar compares their \
valuation with the asking price now. **vs valuation** is how far the price is from it, and \
**vs building** how far it is from the rest of its investment, against their valuations. \
One valuation in ten misses by 20% or more, so a flat far below its valuation is worth a look, \
not a sure bargain. Pick a flat to see its history, and why the LLM valued it as it did."""

ABOUT = """\
Since 2025, developers in Poland must publish the asking price of every flat they sell, every \
day, on [dane.gov.pl](https://dane.gov.pl), each in a format of its own. Flat Price Radar reads \
these files for Wrocław, maps their columns to one schema with an LLM, follows every flat from \
file to file, and values each new flat when it's listed.

How well the valuations did on the flats listed from July to December 2026, which no model \
learned from:

| valuation | median error | 
| --- | --- |
| The price per m² of the investment, or of the 5 nearest | 11.3% |
| XGBoost on the flat and its neighbourhood | 10.4% |
| Llama 3.2 3B, fine-tuned on our data | 7.6% |
| An LLM with the prices of similar flats nearby | 7.1% |
| **The radar: the LLM and XGBoost, mixed four to one** | **6.8%** |

These are asking prices, not the prices flats sell for.

- Code and notebooks: [github.com/Skarbona/flat-price-radar](https://github.com/Skarbona/flat-price-radar)
- Data: [skarbona/flat-price-radar](https://huggingface.co/datasets/skarbona/flat-price-radar)
- Fine-tuned model: [skarbona/flat-price-radar-valuer](https://huggingface.co/skarbona/flat-price-radar-valuer)
"""


def data_files() -> dict[str, Path]:
    """The published files: this machine's when it has them all, else the dataset's on the Hub."""
    local = {name: config.FLATS_PATH.parent / file for name, file in FILES.items()}
    if all(path.exists() for path in local.values()):
        return local
    return {
        name: Path(hf_hub_download(config.HF_DATASET_REPO, file, repo_type="dataset"))
        for name, file in FILES.items()
    }


def matches(table: pd.DataFrame, text: str) -> pd.Series:
    """The rows whose developer, investment, street or number contain the text, in any case."""
    columns = table[["developer", "investment", "street", "unit_id"]].fillna("").astype(str)
    return columns.agg(" ".join, axis=1).str.lower().str.contains(text.strip().lower(), regex=False)


def radar_rows(radar: pd.DataFrame, below: float, size: str, text: str) -> pd.DataFrame:
    """The flats asking at least `below` percent under their valuation, the cheapest first."""
    low, high = SIZES[size]
    rows = radar[(radar["gap"] <= -below / 100) & (radar["area"] >= low) & (radar["area"] < high)]
    if text.strip():
        rows = rows[matches(rows, text)]
    rows = rows.sort_values("gap").head(SHOWN)
    return pd.DataFrame(
        {
            "developer": rows["developer"].map(short_name),
            "street": rows["street"],
            "flat": rows["unit_id"],
            "m²": rows["area"],
            "asking zł/m²": whole(rows["asking_per_m2"]),
            "valuation zł/m²": whole(rows["valuation"]),
            "vs valuation %": whole(rows["gap"] * 100),
            "vs building %": whole(rows["gap_in_site"] * 100),
            "price zł": whole(rows["price"]),
            "id": rows["flat_id"],
        }
    )


def whole(numbers: pd.Series) -> pd.Series:
    """Numbers rounded to whole ones, which the table can still sort as numbers."""
    return numbers.round().astype("Int64")


def offered(flats: pd.DataFrame) -> pd.DataFrame:
    """The flats on offer now, without the few houses, which the valuations leave out too."""
    return flats[(flats["status"] == "on offer") & (flats["property_type"] == "flat")]


def investments(flats: pd.DataFrame, radar: pd.DataFrame) -> pd.DataFrame:
    """The investments with flats on offer: where, how many flats, and their median prices."""
    on_offer = offered(flats).dropna(subset=["latitude"])
    keys = ["developer", "street"]
    places = on_offer.groupby(keys, dropna=False).agg(
        flats=("flat_id", "size"),
        latitude=("latitude", "median"),
        longitude=("longitude", "median"),
        price_per_m2=("price_per_m2", "median"),
    )
    places = places.join(radar.groupby(keys, dropna=False)["gap"].median()).reset_index()
    places["name"] = places["developer"].map(short_name) + ", " + places["street"].fillna("?")
    return places


def investment_map(places: pd.DataFrame) -> go.Figure:
    # A few luxury investments would stretch the colours over prices few flats have.
    typical = places["price_per_m2"].quantile([0.05, 0.95]).tolist()
    figure = px.scatter_map(
        places,
        lat="latitude",
        lon="longitude",
        size="flats",
        color="price_per_m2",
        color_continuous_scale="Viridis",
        range_color=typical,
        hover_name="name",
        hover_data={"flats": True, "price_per_m2": ":,.0f", "gap": ":+.0%"},
        labels={
            "flats": "flats on offer",
            "price_per_m2": "median zł/m²",
            "gap": "vs valuation",
        },
        zoom=10.5,
        center=WROCLAW,
        map_style="open-street-map",
        height=620,
    )
    figure.update_layout(margin={"l": 0, "r": 0, "t": 0, "b": 0})
    return figure


def find_flats(flats: pd.DataFrame, text: str) -> pd.DataFrame:
    """Flats whose developer, investment, street or number contain the text, on offer first."""
    found = flats[matches(flats, text)] if text.strip() else flats.iloc[:0]
    found = found.assign(gone=found["status"] != "on offer")
    found = found.sort_values(["gone", "developer", "unit_id"]).head(FOUND)
    return pd.DataFrame(
        {
            "developer": found["developer"].map(short_name),
            "street": found["street"],
            "flat": found["unit_id"],
            "m²": found["area"],
            "status": found["status"],
            "price zł": found["price"].round(),
            "id": found["flat_id"],
        }
    )


def price_history(prices: pd.DataFrame, flat_id: str) -> go.Figure:
    """The flat's asking price over time, as a line that steps at every change."""
    periods = prices[prices["flat_id"] == flat_id].sort_values("valid_from")
    days = [*periods["valid_from"], periods["valid_to"].iloc[-1]]
    asked = [*periods["price"], periods["price"].iloc[-1]]
    figure = go.Figure(go.Scatter(x=days, y=asked, mode="lines+markers", line_shape="hv"))
    figure.update_layout(
        yaxis_title="asking price, zł", height=360, margin={"l": 0, "r": 0, "t": 20, "b": 0}
    )
    return figure


def flat_summary(flats: pd.DataFrame, radar: pd.DataFrame, flat_id: str) -> str:
    """What we know about a flat, in a few lines of Markdown."""
    flat = flats.set_index("flat_id").loc[flat_id]
    size = f"{flat['area']:g} m²"
    if pd.notna(flat["rooms"]):
        size += f", {flat['rooms']} rooms"
    if pd.notna(flat["floor"]):
        size += f", floor {flat['floor']}"
    seen = (
        f"Seen from {flat['first_seen']:%d %B %Y} to {flat['last_seen']:%d %B %Y}: {flat['status']}"
    )
    lines = [
        f"**{short_name(flat['developer'])}, {flat['street']}, flat {flat['unit_id']}**: {size}",
        seen,
        f"Asking {flat['price']:,.0f} zł, {flat['price_per_m2']:,.0f} zł per m², after "
        f"{flat['price_changes']} price changes; first seen at {flat['first_price']:,.0f} zł",
    ]
    valued = radar[radar["flat_id"] == flat_id]
    if len(valued):
        value = valued.iloc[0]
        lines.append(
            f"Valued at {value['valuation']:,.0f} zł per m² when listed, so it asks "
            f"{value['gap']:+.0%} against its valuation. The LLM: *{value['reason']}*"
        )
    return "\n\n".join(lines)


class Limits:
    """How many questions a visit and a day may ask, since each one is a paid call."""

    def __init__(self, per_visit: int = QUESTIONS_PER_VISIT, per_day: int = QUESTIONS_PER_DAY):
        self.per_visit = per_visit
        self.per_day = per_day
        self.visits: Counter[str] = Counter()
        self.days: Counter[date] = Counter()

    def refusal(self, visit: str, day: date) -> str | None:
        """Why the question can't be answered, or None, counting it, when it can."""
        if self.days[day] >= self.per_day:
            return "I've answered all the questions I can for today. Please come back tomorrow."
        if self.visits[visit] >= self.per_visit:
            return f"That's {self.per_visit} questions, all that one visit can ask."
        self.days[day] += 1
        self.visits[visit] += 1
        return None


def past_turns(history: list[dict]) -> list[dict]:
    """The latest questions and answers of a chat, without the queries shown along the way."""
    turns = [
        {"role": message["role"], "content": message["content"]}
        for message in history
        if isinstance(message.get("content"), str) and not message.get("metadata")
    ]
    return turns[-TURNS_KEPT:]


def build_app(files: dict[str, Path]) -> gr.Blocks:
    flats = pd.read_parquet(files["flats"])
    prices = pd.read_parquet(files["prices"])
    radar = pd.read_parquet(files["radar"])
    report = files["report"].read_text(encoding="utf-8")
    con = database(files["flats"], files["prices"], files["radar"])
    client = OpenAI(max_retries=MAX_RETRIES) if os.getenv("OPENAI_API_KEY") else None
    limits = Limits()
    latest = flats["last_seen"].max()
    on_offer = offered(flats)

    def chat(message: str, history: list[dict], request: gr.Request):
        if client is None:
            return "The chat is off in this copy of the app: it has no OpenAI key."
        refusal = limits.refusal(request.session_hash, date.today())
        if refusal:
            return refusal
        # Each question gets its own cursor: the database is shared, and questions can overlap.
        analyst = Analyst(client, con.cursor())
        answer = analyst.ask(message, past_turns(history))
        queries = [
            gr.ChatMessage(content=f"```sql\n{sql}\n```", metadata={"title": "Query"})
            for sql in analyst.queries
        ]
        return [*queries, gr.ChatMessage(content=answer)]

    def show_flat(found: pd.DataFrame, event: gr.SelectData):
        flat_id = found.iloc[event.index[0]]["id"]
        return flat_summary(flats, radar, flat_id), price_history(prices, flat_id)

    with gr.Blocks(title="Flat Price Radar", fill_width=True) as app:
        gr.Markdown(
            "# Flat Price Radar\nAsking prices of new flats in Wrocław, as developers publish "
            f"them on dane.gov.pl, up to {latest:%d %B %Y}: {len(on_offer):,} flats on offer "
            f"from {on_offer['developer_id'].nunique()} developers."
        )
        with gr.Tab("Radar"):
            gr.Markdown(RADAR_HELP)
            with gr.Row():
                below = gr.Slider(
                    0, 50, value=NOTABLE_GAP * 100, step=5, label="At least this % below it"
                )
                size = gr.Dropdown(list(SIZES), value="any size", label="Size")
                text = gr.Textbox(label="Developer, investment or street", placeholder="Góralska")
            table = gr.Dataframe(
                radar_rows(radar, NOTABLE_GAP * 100, "any size", ""),
                interactive=False,
                wrap=True,
                max_height=480,
                column_widths=["14%", "15%", "10%", "6%", "9%", "9%", "9%", "9%", "9%", "10%"],
                elem_classes=["compact"],
            )
            radar_details = gr.Markdown()
            radar_history = gr.Plot()
            for control in (below, size, text):
                control.change(
                    lambda *filters: radar_rows(radar, *filters), [below, size, text], table
                )
            table.select(show_flat, table, [radar_details, radar_history])
        with gr.Tab("Map"):
            gr.Markdown(
                "The investments with flats on offer, sized by how many, coloured by their "
                "median asking price per m². Investments whose files give no coordinates are "
                "left out."
            )
            gr.Plot(investment_map(investments(flats, radar)))
        with gr.Tab("Flat"):
            query = gr.Textbox(
                label="Find a flat", placeholder="A developer, investment, street or flat number"
            )
            found = gr.Dataframe(
                interactive=False,
                wrap=True,
                max_height=320,
                column_widths=["18%", "18%", "16%", "8%", "12%", "13%", "15%"],
                elem_classes=["compact"],
            )
            gr.Markdown("Pick a flat in the table to see its history.")
            details = gr.Markdown()
            history = gr.Plot()
            query.submit(lambda text: find_flats(flats, text), query, found)
            found.select(show_flat, found, [details, history])
        with gr.Tab("Ask"):
            gr.Markdown(
                "Questions about the market, in English or Polish. The agent answers them "
                "with SQL queries on the data, shown above its answers."
            )
            gr.ChatInterface(chat, examples=EXAMPLES)
        with gr.Tab("Weekly report"):
            gr.Markdown(report)
        with gr.Tab("About"):
            gr.Markdown(ABOUT)
    return app


def main() -> None:
    config.setup_logging()
    build_app(data_files()).launch(css=CSS)
