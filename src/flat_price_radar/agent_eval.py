"""Questions with known answers, to measure how often the agent gets them right.

Each question's answer comes from a query of ours, run when the agent is tested, so the
answers stay right as the data grows. A number counts as right when any number in the agent's
answer is within the tolerance of ours; a name, when the agent's answer contains it.
"""

import re
from dataclasses import dataclass

from flat_price_radar import config
from flat_price_radar.agent import Analyst
from flat_price_radar.llm_valuation import short_name

# Thousands grouped by spaces, as in Polish ('55 424,88'), or by commas or dots ('55,424.88').
NUMBER = re.compile(r"\d{1,3}(?:[ \u00a0\u202f]\d{3})+(?:[.,]\d+)?|\d+(?:[.,]\d+)*")


@dataclass(frozen=True)
class Question:
    text: str
    sql: str
    tolerance: float | None = 0.0
    """How far, as a share, a number may be from ours; None when the answer is a name."""


ON_OFFER = "FROM flats WHERE status = 'on offer'"
QUESTIONS = [
    Question("How many flats and houses are on offer now?", f"SELECT count(*) {ON_OFFER}"),
    Question(
        "What is the median asking price per m² of the flats on offer now?",
        f"SELECT median(price_per_m2) {ON_OFFER} AND property_type = 'flat'",
        tolerance=0.02,
    ),
    Question(
        "Which developer has the most flats and houses on offer now?",
        f"SELECT developer {ON_OFFER} GROUP BY developer ORDER BY count(*) DESC LIMIT 1",
        tolerance=None,
    ),
    Question(
        "How many developers have flats or houses on offer now?",
        f"SELECT count(DISTINCT developer_id) {ON_OFFER}",
        tolerance=0.03,
    ),
    Question(
        "How many flats and houses left the offer, sold or withdrawn, in November 2026?",
        "SELECT count(*) FROM flats WHERE status = 'gone' "
        "AND gone_on >= '2026-11-01' AND gone_on < '2026-12-01'",
    ),
    Question(
        "How many of the flats and houses on offer now ask less than when they were first seen?",
        f"SELECT count(*) {ON_OFFER} AND price < first_price",
    ),
    Question(
        "What is the average area of the 3-room flats on offer now, in m²?",
        f"SELECT avg(area) {ON_OFFER} AND property_type = 'flat' AND rooms = 3",
        tolerance=0.01,
    ),
    Question(
        "What is the highest asking price per m² of a flat on offer now?",
        f"SELECT max(price_per_m2) {ON_OFFER} AND property_type = 'flat'",
        tolerance=0.01,
    ),
    Question(
        "On which street are the most flats asking over 20% below the radar's valuation?",
        "SELECT street FROM radar WHERE gap <= -0.2 GROUP BY street ORDER BY count(*) DESC LIMIT 1",
        tolerance=None,
    ),
    Question(
        "What is the asking price now of the flat with the developer's number WRO_JOD-C-33?",
        "SELECT price FROM flats WHERE unit_id = 'WRO_JOD-C-33'",
    ),
]


def numbers(text: str) -> list[float]:
    """The numbers in an answer, English or Polish: '8,025 at 55 424,88 zł' -> [8025, 55424.88].

    A comma or a dot followed by three digits groups thousands; followed by any other number
    of digits, it's the decimal mark.
    """
    found = []
    for number in NUMBER.findall(text):
        parts = re.split(r"[.,]", re.sub(r"[ \u00a0\u202f]", "", number))
        if len(parts) > 1 and len(parts[-1]) != 3:
            found.append(float("".join(parts[:-1]) + "." + parts[-1]))
        else:
            found.append(float("".join(parts)))
    return found


def is_right(question: Question, answer: str, expected) -> bool:
    if question.tolerance is None:
        return short_name(str(expected)).lower() in answer.lower()
    margin = question.tolerance * abs(expected)
    return any(abs(number - expected) <= margin for number in numbers(answer))


def main() -> None:
    config.setup_logging()
    analyst = Analyst()
    right = 0
    for number, question in enumerate(QUESTIONS, start=1):
        expected = analyst.con.execute(question.sql).fetchone()[0]
        queries_before = len(analyst.queries)
        answer = analyst.ask(question.text)
        ok = is_right(question, answer, expected)
        right += ok
        queries = len(analyst.queries) - queries_before
        print(f"{number:2d}. {'right' if ok else 'WRONG'}: {question.text}")
        print(f"    expected {expected}; {queries} queries; answer: {' '.join(answer.split())}")
    print(f"\n{right} of {len(QUESTIONS)} right, for about ${analyst.cost:.3f}")
