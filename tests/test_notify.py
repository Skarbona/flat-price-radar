import json

import httpx

from flat_price_radar import notify


def test_without_a_channel_nothing_is_sent(monkeypatch):
    monkeypatch.delenv("NTFY_TOPIC", raising=False)
    assert not notify.send("Title", "Text", tags=["house"])


def test_notifications_go_as_json_with_polish_letters_intact(monkeypatch):
    monkeypatch.setenv("NTFY_TOPIC", "secret-channel")
    sent = []

    def ntfy(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content))
        return httpx.Response(200)

    title = "Obniżka na Góralskiej"
    assert notify.send(title, "−12%", tags=["house"], transport=httpx.MockTransport(ntfy))
    assert sent == [
        {
            "topic": "secret-channel",
            "title": title,
            "message": "−12%",
            "tags": ["house"],
            "markdown": False,
        }
    ]
