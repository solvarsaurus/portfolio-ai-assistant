"""Build the app from environment variables.

Run: uvicorn filings.config:app --factory --host 127.0.0.1 --port 8001 --workers 1
"""

import os
from collections.abc import Mapping

import httpx
from fastapi import FastAPI

from filings.api import BUDGET_KEY, Deps, create_app
from filings.db import connect
from filings.embed import llama_embedder
from filings.llm import GroqLLM, groq_client

DEFAULT_MODEL = "openai/gpt-oss-120b"
DEFAULT_DAILY_TOKENS = 90000
EMBED_TIMEOUT = httpx.Timeout(5.0, connect=1.0)


def _required(env: Mapping[str, str], name: str) -> str:
    value = env.get(name, "").strip()
    if not value:
        raise SystemExit(f"{name} is not set")
    return value


def load(env: Mapping[str, str] = os.environ) -> Deps:
    api_key = _required(env, "GROQ_API_KEY")
    dsn = _required(env, "DATABASE_URL")
    embed_url = _required(env, "EMBED_URL")
    model = env.get("GROQ_MODEL") or DEFAULT_MODEL
    daily = int(env.get("P1_DAILY_TOKENS") or DEFAULT_DAILY_TOKENS)
    proxies = env.get("TRUSTED_PROXIES") or "127.0.0.1"
    pool = connect(dsn)
    return Deps(
        pool=pool,
        embedder=llama_embedder(embed_url, httpx.Client(timeout=EMBED_TIMEOUT)),
        llm=GroqLLM(groq_client(api_key), pool, model=model, slices={BUDGET_KEY: daily}),
        model_id=model,
        trusted_proxies=frozenset(p.strip() for p in proxies.split(",") if p.strip()),
    )


def app() -> FastAPI:
    """uvicorn factory. ROOT_PATH is passed to uvicorn as --root-path."""
    return create_app(load())
