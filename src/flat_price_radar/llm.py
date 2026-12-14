"""The LLM the project calls, and what it costs.

Kept apart from the modules that call it, so that the web app can use the agent without the
machine-learning libraries the valuation needs.
"""

MODEL = "gpt-6-luna"
# The SDK retries rate limits and server errors on its own, waiting longer each time.
MAX_RETRIES = 8
# Dollars per token of the model, to report what a run cost.
INPUT_PRICE = 0.10 / 1_000_000
OUTPUT_PRICE = 0.50 / 1_000_000
