from huggingface_hub.utils import filter_repo_objects

from flat_price_radar import config
from flat_price_radar.state import STATE


def kept(path) -> bool:
    relative = path.relative_to(config.DATA_DIR).as_posix()
    return list(filter_repo_objects([relative], allow_patterns=STATE)) == [relative]


def test_the_state_keeps_what_the_pipeline_cannot_rebuild():
    for path in [
        config.HISTORY_DIR / "rows.parquet",
        config.HISTORY_DIR / "collect.json",
        config.CATALOG_PATH,
        config.MAPPINGS_PATH,
        config.LLM_CACHE_PATH,
        config.LLM_KEPT_PATH,
        config.HUNTER_MEMORY_PATH,
        config.REPORTS_DIR / "2026-12-14.md",
    ]:
        assert kept(path), path


def test_the_state_leaves_out_what_the_pipeline_rebuilds_or_never_needs():
    for path in [
        config.FILES_DIR / "3123522.csv",
        config.OFFERS_PATH,
        config.FLATS_PATH,
        config.RADAR_PATH,
        config.LATEST_FILES_PATH,
    ]:
        assert not kept(path), path
