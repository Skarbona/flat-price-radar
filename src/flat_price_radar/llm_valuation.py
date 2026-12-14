"""Value flats with an LLM, from the prices of flats listed before them nearby (RAG).

Retrieval-augmented generation: for each flat we retrieve what our data says about its own
investment and the nearest other ones, and put it in the prompt. The model adds what it knows
about Wrocław: its districts, streets and developers.
"""

import hashlib
import json
import logging
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from openai import OpenAI, OpenAIError
from pydantic import BaseModel, Field, ValidationError
from tqdm import tqdm

from flat_price_radar import config
from flat_price_radar.baselines import nearest_places
from flat_price_radar.boosting import centre_km
from flat_price_radar.llm import INPUT_PRICE, MAX_RETRIES, MODEL, OUTPUT_PRICE
from flat_price_radar.names import short_name
from flat_price_radar.valuation import COORDINATES, VALIDATION_FROM, listings, walk_forward

logger = logging.getLogger(__name__)

NEARBY_SITES = 8
SIMILAR_FLATS = 5
WORKERS = 16

SYSTEM_PROMPT = """\
You value new flats in Wrocław, Poland. A developer has just listed a flat for sale, and you
estimate its asking price per m² in zł.
You get the flat, and the asking prices of flats listed before it: on the same investment, when
it has some, and on the nearest other investments.
Flats on the same investment are the best guide: place the flat among them by its area, rooms
and floor. For a new investment, weigh its neighbours together with what you know about the
district, the street and the developer. Mind when each price was set."""


class Valuation(BaseModel):
    reason: str = Field(description="One short sentence on what drove the estimate")
    price_per_m2: int = Field(description="The estimated asking price per m², in zł")


def site_summaries(flats: pd.DataFrame) -> pd.DataFrame:
    """Who builds each site, where, and at what prices its flats were listed."""
    grouped = flats.groupby("site")
    summaries = grouped.agg(
        developer=("developer", "first"),
        flats=("flat_id", "size"),
        area=("area", "median"),
        price_per_m2=("price_per_m2", "median"),
        first_listed=("listed_on", "min"),
        last_listed=("listed_on", "max"),
        latitude=("latitude", "median"),
        longitude=("longitude", "median"),
    )
    for column in ["street", "investment", "postal_code"]:
        summaries[column] = grouped[column].agg(_most_common)
    return summaries


def _most_common(values: pd.Series) -> str | None:
    counts = values.dropna().value_counts()
    return counts.index[0] if len(counts) else None


def prompts(train: pd.DataFrame, flats: pd.DataFrame) -> list[str]:
    """The prompt for each flat, from what the train flats, listed before, say about its site
    and the sites nearest to it."""
    sites = site_summaries(train)
    flats_by_site = dict(tuple(train.groupby("site")))
    located_sites = sites.dropna(subset=COORDINATES)
    nearby: list[list[tuple[str, float]]] = [[] for _ in range(len(flats))]
    has_location = flats["latitude"].notna().to_numpy()
    if has_location.any() and len(located_sites):
        # One more than needed: the flat's own site is often the nearest, and it's left out.
        count = min(NEARBY_SITES + 1, len(located_sites))
        distances, rows = nearest_places(located_sites, flats[has_location], count)
        for position, km, row in zip(np.flatnonzero(has_location), distances, rows, strict=True):
            nearby[position] = list(zip(located_sites.index[row], km, strict=True))
    centre = centre_km(flats).to_numpy()
    return [
        flat_prompt(flat, sites, flats_by_site, near, km)
        for flat, near, km in zip(flats.itertuples(index=False), nearby, centre, strict=True)
    ]


def flat_prompt(
    flat,
    sites: pd.DataFrame,
    flats_by_site: dict[str, pd.DataFrame],
    nearby: list[tuple[str, float]],
    centre: float,
) -> str:
    lines = [
        f"The flat, listed on {flat.listed_on:%Y-%m-%d}:",
        f"- developer: {short_name(flat.developer)}",
    ]
    if isinstance(flat.investment, str):
        lines.append(f"- investment: {flat.investment}")
    address = ", ".join(part for part in (flat.street, flat.postal_code) if isinstance(part, str))
    lines.append(f"- address: {address or 'unknown'}, Wrocław")
    if not np.isnan(centre):
        lines.append(
            f"- location: {flat.latitude:.4f}, {flat.longitude:.4f}, "
            f"{centre:.1f} km from the main square"
        )
    lines.append(f"- {describe(flat)}")

    if flat.site in flats_by_site:
        own = flats_by_site[flat.site]
        closest_areas = np.argsort(np.abs(own["area"].to_numpy() - flat.area), kind="stable")
        lines += [
            "",
            f"The same investment: {listed(sites.loc[flat.site])}. Its most similar flats:",
        ]
        lines += [
            f"- {describe(other)}: {other.price_per_m2:,.0f} zł per m², "
            f"listed {other.listed_on:%Y-%m-%d}"
            for other in own.iloc[closest_areas[:SIMILAR_FLATS]].itertuples(index=False)
        ]

    others = [(site, km) for site, km in nearby if site != flat.site][:NEARBY_SITES]
    if others:
        lines += ["", "The nearest other investments:"]
        lines += [
            f"- {km:.1f} km: {name(sites.loc[site])}; {listed(sites.loc[site])}"
            for site, km in others
        ]
    else:
        same_code = sites[(sites["postal_code"] == flat.postal_code) & (sites.index != flat.site)]
        if len(same_code):
            lines += ["", "Other investments with the same postal code:"]
            lines += [
                f"- {name(site)}; {listed(site)}"
                for _, site in same_code.nlargest(NEARBY_SITES, "flats").iterrows()
            ]
    return "\n".join(lines)


def describe(flat) -> str:
    """'57.75 m², 3 rooms, floor 7', leaving out what the developer's file doesn't give."""
    parts = [f"{flat.area:g} m²"]
    if pd.notna(flat.rooms):
        parts.append(f"{int(flat.rooms)} rooms")
    if pd.notna(flat.floor):
        parts.append(f"floor {int(flat.floor)}")
    return ", ".join(parts)


def name(site: pd.Series) -> str:
    investment = f" ({site['investment']})" if isinstance(site["investment"], str) else ""
    return f"{short_name(site['developer'])}, {site['street'] or 'street unknown'}{investment}"


def listed(site: pd.Series) -> str:
    first, last = f"{site['first_listed']:%Y-%m}", f"{site['last_listed']:%Y-%m}"
    when = f"in {first}" if first == last else f"from {first} to {last}"
    return (
        f"{site['flats']} flats listed {when}, median {site['area']:.0f} m² "
        f"and {site['price_per_m2']:,.0f} zł per m²"
    )


def cache_key(prompt: str) -> str:
    """Changes with the model, the instructions or the prompt, so changing any of them asks anew."""
    return hashlib.sha1(json.dumps([MODEL, SYSTEM_PROMPT, prompt]).encode()).hexdigest()


def version() -> str:
    """Changes with the model or the instructions, after which every flat is worth asking anew."""
    return hashlib.sha1(json.dumps([MODEL, SYSTEM_PROMPT]).encode()).hexdigest()


def load_kept(path: Path) -> dict[str, str]:
    """The cache key of the answer each flat got first, unless the model or instructions changed."""
    if not path.exists():
        return {}
    kept = json.loads(path.read_text())
    return kept["flats"] if kept["version"] == version() else {}


def load_cache(path: Path) -> dict[str, dict]:
    answers = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            # A run stopped while writing leaves its last line cut off.
            try:
                answer = json.loads(line)
            except json.JSONDecodeError:
                continue
            answers[answer["key"]] = answer
    return answers


class LlmValuer:
    """Guesses prices per m² with an LLM, called like any model: valuer(train, test).

    Every answer goes to a cache file, so each prompt is paid for once, and running again
    only asks about what's new.

    With a kept_path, as the radar runs it, each flat also keeps the answer it got first. The
    radar values a flat once, in the month it's listed, but later files can still change what
    its prompt says, such as the coordinates of its site, and that shouldn't ask about it again.
    """

    def __init__(
        self,
        client: OpenAI | None = None,
        cache_path: Path = config.LLM_CACHE_PATH,
        workers: int = WORKERS,
        kept_path: Path | None = None,
    ):
        self.client = client
        self.cache_path = cache_path
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.cache = load_cache(cache_path)
        self.kept_path = kept_path
        self.kept = load_kept(kept_path) if kept_path else None
        self.workers = workers
        self.answers: dict[str, dict | None] = {}
        self.spent = {"calls": 0, "input": 0, "output": 0}
        self.failed = 0
        self._lock = threading.Lock()

    @property
    def cost(self) -> float:
        """Dollars spent on the calls this valuer made."""
        return self.spent["input"] * INPUT_PRICE + self.spent["output"] * OUTPUT_PRICE

    def __call__(self, train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
        keys = []
        missing = {}
        for flat_id, prompt in zip(test["flat_id"], prompts(train, test), strict=True):
            key = (self.kept or {}).get(flat_id)
            if key not in self.cache:
                key = cache_key(prompt)
                if key not in self.cache:
                    missing[key] = prompt
            keys.append(key)
        if missing:
            self.client = self.client or OpenAI(max_retries=MAX_RETRIES)
            month = f"{test['listed_on'].min():%Y-%m}"
            with ThreadPoolExecutor(self.workers) as pool:
                asked = pool.map(self._ask, missing.items())
                for _ in tqdm(asked, f"flats listed in {month}", total=len(missing)):
                    pass
        guesses = []
        for flat_id, key in zip(test["flat_id"], keys, strict=True):
            answer = self.cache.get(key)
            self.answers[flat_id] = answer
            if answer and self.kept is not None:
                self.kept[flat_id] = key
            guesses.append(answer["price_per_m2"] if answer else np.nan)
        return np.array(guesses, dtype=float)

    def save_kept(self) -> None:
        self.kept_path.write_text(json.dumps({"version": version(), "flats": self.kept}))

    def _ask(self, item: tuple[str, str]) -> None:
        key, prompt = item
        try:
            response = self.client.chat.completions.parse(
                model=MODEL,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": prompt},
                ],
                response_format=Valuation,
                reasoning_effort="low",
            )
            valuation = response.choices[0].message.parsed
        except (OpenAIError, ValidationError) as error:
            valuation = None
            logger.warning("No valuation: %s", error)
        if valuation is None:
            with self._lock:
                self.failed += 1
            return
        answer = {
            "key": key,
            **valuation.model_dump(),
            "input_tokens": response.usage.prompt_tokens,
            "output_tokens": response.usage.completion_tokens,
        }
        with self._lock:
            self.cache[key] = answer
            self.spent["calls"] += 1
            self.spent["input"] += answer["input_tokens"]
            self.spent["output"] += answer["output_tokens"]
            with self.cache_path.open("a", encoding="utf-8") as file:
                file.write(json.dumps(answer, ensure_ascii=False) + "\n")


def main() -> None:
    config.setup_logging()
    data = listings(pd.read_parquet(config.FLATS_PATH))
    valuer = LlmValuer()
    guessed = walk_forward(data, valuer, VALIDATION_FROM)
    guessed["reason"] = [
        (valuer.answers.get(flat_id) or {}).get("reason") for flat_id in guessed["flat_id"]
    ]
    columns = ["flat_id", "listed_on", "known_site", "price_per_m2", "guess", "reason"]
    guessed[columns].to_parquet(config.LLM_VALUATIONS_PATH)
    valued = guessed["guess"].notna().sum()
    print(f"Valued {valued:,} of {len(guessed):,} flats listed since {VALIDATION_FROM:%B %Y}")
    print(
        f"{valuer.spent['calls']:,} paid calls, {valuer.spent['input']:,} input and "
        f"{valuer.spent['output']:,} output tokens: about ${valuer.cost:.2f}"
    )
    if valuer.failed:
        print(f"{valuer.failed} calls failed; run again to retry them")
