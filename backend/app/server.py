"""ASGI entry point: `uvicorn app.server:app`.

Kept separate from main.py so importing `create_app` in tests does not build
the real embedder, vector store and API client as a side effect.
"""

import logging

from .main import create_app

logging.basicConfig(level=logging.INFO)

app = create_app()
