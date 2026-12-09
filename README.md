# Flat Price Radar

Tracking asking prices of new flats in Poland, built on the open data that developers have had to publish daily on [dane.gov.pl](https://dane.gov.pl) since September 2025.

Work in progress.

## Development

Requires [uv](https://docs.astral.sh/uv/).

```bash
uv sync
cp .env.example .env  # then fill in your keys
uv run check-env
uv run pytest
```
