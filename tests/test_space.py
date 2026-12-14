from flat_price_radar.space import APP_URL, page


def test_the_space_page_frames_the_app_at_its_address():
    url = "https://skarbona--flat-price-radar-ui.modal.run"
    html = page(url)
    assert APP_URL not in html
    assert f'<iframe src="{url}"' in html and f'<a href="{url}"' in html
