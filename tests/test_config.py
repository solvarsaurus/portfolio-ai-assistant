import pytest

from filings.config import load
from filings.llm import GroqLLM
from tests.conftest import TEST_DSN


def test_missing_groq_key_stops_startup() -> None:
    with pytest.raises(SystemExit, match="GROQ_API_KEY"):
        load({"DATABASE_URL": TEST_DSN, "EMBED_URL": "http://127.0.0.1:8080"})


def test_missing_database_url_stops_startup() -> None:
    with pytest.raises(SystemExit, match="DATABASE_URL"):
        load({"GROQ_API_KEY": "k", "EMBED_URL": "http://127.0.0.1:8080"})


def test_env_builds_deps() -> None:
    deps = load(
        {
            "DATABASE_URL": TEST_DSN,
            "EMBED_URL": "http://127.0.0.1:8080",
            "GROQ_API_KEY": "k",
            "TRUSTED_PROXIES": "127.0.0.1, 10.0.0.1",
            "P1_DAILY_TOKENS": "190000",
        }
    )
    try:
        assert deps.model_id == "openai/gpt-oss-120b"
        assert deps.trusted_proxies == frozenset({"127.0.0.1", "10.0.0.1"})
        assert isinstance(deps.llm, GroqLLM)
        assert deps.llm.slices == {"p1": 190000}
    finally:
        deps.pool.close()


def test_trusted_proxies_default_is_localhost() -> None:
    deps = load({"DATABASE_URL": TEST_DSN, "EMBED_URL": "http://e", "GROQ_API_KEY": "k"})
    try:
        assert deps.trusted_proxies == frozenset({"127.0.0.1"})
        assert isinstance(deps.llm, GroqLLM)
        assert deps.llm.slices == {"p1": 90000}
    finally:
        deps.pool.close()
