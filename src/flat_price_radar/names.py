"""Short names of developers, for prompts, messages and the web app."""

import re

LEGAL_FORM = re.compile(r"\s+(sp\.|spółka|s\.a\.)", re.IGNORECASE)


def short_name(developer: str) -> str:
    """The developer's name without its legal form: 'ATAL Spółka Akcyjna' -> 'ATAL'."""
    return LEGAL_FORM.split(developer, maxsplit=1)[0].strip(' "–-,')
