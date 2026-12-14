"""Check that the local environment is ready: Python, API keys, Hugging Face and dane.gov.pl."""

import os
import sys
from pathlib import Path

import httpx
from huggingface_hub import whoami

from flat_price_radar import config

OK, WARN, FAIL = "OK", "WARN", "FAIL"


def check_python() -> tuple[str, str]:
    version = sys.version.split()[0]
    in_project_venv = Path(sys.prefix).resolve() == (config.PROJECT_ROOT / ".venv").resolve()
    if sys.version_info[:2] != (3, 12) or not in_project_venv:
        return FAIL, f"Python {version} at {sys.executable}, expected 3.12 from the project .venv"
    return OK, f"Python {version} from the project .venv"


def check_openai_key() -> tuple[str, str]:
    key = os.getenv("OPENAI_API_KEY", "")
    if not key:
        return FAIL, "OPENAI_API_KEY is missing from .env"
    if not key.startswith("sk-"):
        return FAIL, "OPENAI_API_KEY does not start with sk-, check for typos"
    return OK, f"OPENAI_API_KEY found, starts with {key[:8]}"


def can_write_to_own_repos(user: dict) -> bool:
    token = user.get("auth", {}).get("accessToken", {})
    if token.get("role") == "write":
        return True
    scopes = (token.get("fineGrained") or {}).get("scoped", [])
    return any(
        scope["entity"]["name"] == user["name"] and "repo.write" in scope["permissions"]
        for scope in scopes
    )


def check_huggingface() -> tuple[str, str]:
    try:
        user = whoami()
    except Exception as error:
        return FAIL, f"Hugging Face login failed: {error}"
    if not can_write_to_own_repos(user):
        return WARN, f"Hugging Face: token for {user['name']} cannot write to repos"
    return OK, f"Hugging Face: token for {user['name']} can write to repos"


def check_dane_gov() -> tuple[str, str]:
    try:
        response = httpx.get(
            f"{config.DANE_GOV_API_URL}/datasets",
            params={"per_page": 1},
            headers={"User-Agent": config.USER_AGENT, "Accept": "application/json"},
            timeout=30,
        )
        response.raise_for_status()
    except httpx.TimeoutException:
        return WARN, "dane.gov.pl did not answer within 30 s, the API is sometimes slow"
    except httpx.HTTPError as error:
        return FAIL, f"dane.gov.pl request failed: {error}"
    count = response.json()["meta"]["count"]
    return OK, f"dane.gov.pl reachable, {count:,} datasets on the portal"


def check_ntfy_topic() -> tuple[str, str]:
    # The topic is the only secret of an ntfy channel, so its name is never printed.
    topic = os.getenv("NTFY_TOPIC", "")
    if not topic:
        return WARN, "NTFY_TOPIC is missing from .env: alerts are printed instead of pushed"
    return OK, f"NTFY_TOPIC found, {len(topic)} characters long"


CHECKS = (check_python, check_openai_key, check_huggingface, check_dane_gov, check_ntfy_topic)


def main() -> None:
    results = [check() for check in CHECKS]
    for status, message in results:
        print(f"[{status:>4}] {message}")
    if any(status == FAIL for status, _ in results):
        sys.exit(1)


if __name__ == "__main__":
    main()
