"""Publish the web app as a Hugging Face Space: the files in space/, and this package."""

import os
import shutil
import tempfile
from pathlib import Path

from huggingface_hub import HfApi

from flat_price_radar import config

SPACE_DIR = config.PROJECT_ROOT / "space"
PACKAGE_DIR = Path(__file__).parent


def main() -> None:
    api = HfApi()
    api.create_repo(
        config.HF_SPACE_REPO, repo_type="space", space_sdk="gradio", private=False, exist_ok=True
    )
    # A key of its own, with a spending limit, since anyone can chat with a public Space.
    key = os.getenv("SPACE_OPENAI_API_KEY")
    if key:
        api.add_space_secret(config.HF_SPACE_REPO, "OPENAI_API_KEY", key)
    with tempfile.TemporaryDirectory() as folder:
        shutil.copytree(SPACE_DIR, folder, dirs_exist_ok=True)
        ignored = shutil.ignore_patterns("__pycache__", "*.pyc")
        shutil.copytree(PACKAGE_DIR, Path(folder) / "flat_price_radar", ignore=ignored)
        api.upload_folder(
            folder_path=folder,
            repo_id=config.HF_SPACE_REPO,
            repo_type="space",
            commit_message="Publish the app",
        )
    chat = "with the chat on" if key else "with the chat off: SPACE_OPENAI_API_KEY isn't set"
    print(f"Published https://huggingface.co/spaces/{config.HF_SPACE_REPO}, {chat}")
