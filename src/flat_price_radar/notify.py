"""Push notifications to a phone, through ntfy.sh."""

import os

import httpx

from flat_price_radar import config


def send(
    title: str,
    message: str,
    tags: list[str],
    markdown: bool = False,
    transport: httpx.BaseTransport | None = None,
) -> bool:
    """Push a notification to the NTFY_TOPIC channel. False when there's no channel to push to.

    It uses ntfy's JSON API: unlike the plain one, which puts the title in an HTTP header,
    it takes Polish letters in titles.
    """
    topic = os.getenv("NTFY_TOPIC")
    if not topic:
        return False
    notification = {
        "topic": topic,
        "title": title,
        "message": message,
        "tags": tags,
        "markdown": markdown,
    }
    with httpx.Client(transport=transport, timeout=30) as client:
        client.post(config.NTFY_URL, json=notification).raise_for_status()
    return True
