"""Publish the Hugging Face Space: a static page that shows the app running on Modal.

Hugging Face hosts static Spaces for free, while Gradio Spaces need a PRO subscription.
"""

import shutil
import tempfile
from pathlib import Path

from huggingface_hub import HfApi

from flat_price_radar import config

SPACE_DIR = config.PROJECT_ROOT / "space"
APP_URL = "{{APP_URL}}"


def app_url() -> str:
    """The address Modal gave the deployed app."""
    import modal

    return modal.Function.from_name(config.MODAL_APP, "ui").get_web_url()


def page(url: str) -> str:
    return (SPACE_DIR / "index.html").read_text(encoding="utf-8").replace(APP_URL, url)


def main() -> None:
    url = app_url()
    api = HfApi()
    api.create_repo(
        config.HF_SPACE_REPO, repo_type="space", space_sdk="static", private=False, exist_ok=True
    )
    with tempfile.TemporaryDirectory() as folder:
        shutil.copy(SPACE_DIR / "README.md", folder)
        (Path(folder) / "index.html").write_text(page(url), encoding="utf-8")
        # A new static Space comes with template files, such as style.css, which we don't use.
        api.upload_folder(
            folder_path=folder,
            repo_id=config.HF_SPACE_REPO,
            repo_type="space",
            commit_message=f"Show the app at {url}",
            delete_patterns="*",
        )
    print(f"Published https://huggingface.co/spaces/{config.HF_SPACE_REPO}, showing {url}")
