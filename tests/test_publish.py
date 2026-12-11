import pandas as pd

from flat_price_radar.publish import dataset_card


def test_the_dataset_card_states_the_numbers_of_the_published_data():
    flats = pd.DataFrame(
        {
            "developer_id": [1, 1, 2],
            "status": ["on offer", "gone", "on offer"],
            "first_seen": pd.to_datetime(["2025-09-14", "2025-10-05", "2026-01-11"]),
            "last_seen": pd.to_datetime(["2026-12-11", "2026-03-01", "2026-12-11"]),
        }
    )

    card = dataset_card(flats, layouts=69)

    assert card.startswith("---\nlicense: cc-by-4.0\n")
    assert "since 2025-09-14" in card
    assert "3 properties from 2 developers, 2 of them on offer on 2026-12-11" in card
    assert "maps 69 different column layouts" in card
