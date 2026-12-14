"""Keep the pipeline's state on Hugging Face, so a fresh machine carries on where the last run
stopped: `uv run pull-state` before the daily run, and `uv run push-state` after it.

The state is what the pipeline can't rebuild from the rest, or only by paying for LLM calls again.
"""

from huggingface_hub import HfApi, snapshot_download

from flat_price_radar import config

STATE = [
    "history/*",  # every row read from the price files, and the last file read
    "catalog/datasets.parquet",  # which datasets on the portal aren't price lists
    "normalized/mappings.json",  # how the LLM mapped each layout of columns
    "valuations/llm_cache.jsonl",  # every LLM valuation, paid for once
    "valuations/llm_kept.json",  # which of them each flat keeps
    "agent/memory.json",  # the alerts already pushed
    "reports/*.md",  # the weekly reports
]


def pull() -> None:
    snapshot_download(config.HF_STATE_REPO, repo_type="dataset", local_dir=config.DATA_DIR)
    print(f"Pulled the state from {config.HF_STATE_REPO} into {config.DATA_DIR}")


def push() -> None:
    api = HfApi()
    api.create_repo(config.HF_STATE_REPO, repo_type="dataset", private=True, exist_ok=True)
    api.upload_folder(
        folder_path=config.DATA_DIR,
        repo_id=config.HF_STATE_REPO,
        repo_type="dataset",
        allow_patterns=STATE,
        commit_message="Update the pipeline's state",
    )
    print(f"Pushed the state to https://huggingface.co/datasets/{config.HF_STATE_REPO}")
