import pandas as pd

from flat_price_radar.backfill import weekly_snapshots


def test_weekly_snapshots_keep_the_last_file_of_each_week():
    resources = pd.DataFrame(
        {
            "dataset_id": [1, 1, 1, 1, 1, 2],
            "resource_id": [10, 11, 12, 13, 14, 20],
            # Monday and Sunday of one week, Tuesday of the next, a file dated ahead, no date.
            "data_date": [
                "2026-11-30",
                "2026-12-06",
                "2026-12-08",
                "2027-01-31",
                None,
                "2026-12-01",
            ],
        }
    )

    snapshots = weekly_snapshots(resources, today="2026-12-10")

    assert snapshots["resource_id"].tolist() == [11, 12, 20]
