"""The web app on Modal: `uv run modal deploy deploy/modal_app.py`.

Modal runs the Gradio app in a container that starts when someone opens it, and stops after a
quiet spell, so it costs nothing while nobody looks. The Hugging Face Space shows it in a frame.
"""

import os

import modal

from flat_price_radar import config

image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install(
        "duckdb>=2.0.1",
        "gradio==6.33.0",
        "huggingface-hub>=2.6.0",
        "numpy>=2.5.5",
        "openai>=3.66.0",
        "pandas>=3.1.2",
        "plotly>=7.2.0",
        "pyarrow>=26.0.1",
        "python-dotenv>=1.2.4",
    )
    .add_local_python_source("flat_price_radar")
)

if modal.is_local():
    # The chat's key of its own, with a spending limit, since anyone can use the app. It comes
    # from .env on a laptop, and from the repository's secrets in GitHub Actions.
    key = os.environ.get("SPACE_OPENAI_API_KEY")
    if not key:
        raise RuntimeError("SPACE_OPENAI_API_KEY is not set, so the app's chat would be off")
    chat_key = modal.Secret.from_dict({"OPENAI_API_KEY": key})
else:
    chat_key = modal.Secret.from_dict({})

app = modal.App(config.MODAL_APP)


# Gradio keeps each visitor's session in one process, so there is one container at most.
@app.function(image=image, secrets=[chat_key], max_containers=1, scaledown_window=10 * 60)
@modal.concurrent(max_inputs=50)
@modal.asgi_app()
def ui():
    import gradio as gr
    from fastapi import FastAPI

    from flat_price_radar.app import CSS, build_app, data_files

    config.setup_logging()
    blocks = build_app(data_files())
    return gr.mount_gradio_app(FastAPI(), blocks, path="/", css=CSS, ssr_mode=False)
