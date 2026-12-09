from flat_price_radar import config


def test_project_root_points_at_repository():
    assert (config.PROJECT_ROOT / "pyproject.toml").is_file()
