import json
import math

import httpx
import pytest

from filings.embed import QUERY_PREFIX, embed_query, llama_embedder


def server(shape: str, calls: list[list[str]]) -> httpx.Client:
    """Fake llama.cpp /embedding endpoint. Vector i = [i + 1, 0, 0, ...] * 3 (not normalized)."""

    def handle(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/embedding"
        texts = json.loads(request.content)["content"]
        calls.append(texts)
        out = []
        for i in range(len(texts)):
            v = [3.0 * (i + 1)] + [0.0] * 383
            out.append({"index": i, "embedding": [v] if shape == "nested" else v})
        return httpx.Response(200, json=out)

    return httpx.Client(transport=httpx.MockTransport(handle), base_url="http://embed.test")


def test_embedder_batches_32_and_normalizes() -> None:
    calls: list[list[str]] = []
    embed = llama_embedder("http://embed.test", server("flat", calls))
    vectors = embed([f"t{i}" for i in range(70)])
    assert [len(c) for c in calls] == [32, 32, 6]
    assert len(vectors) == 70
    for v in vectors:
        assert len(v) == 384
        assert math.isclose(math.sqrt(sum(x * x for x in v)), 1.0)


def test_embedder_accepts_nested_pooled_shape() -> None:
    embed = llama_embedder("http://embed.test", server("nested", []))
    (v,) = embed(["one"])
    assert v[0] == 1.0 and len(v) == 384


def test_embed_query_adds_bge_prefix() -> None:
    calls: list[list[str]] = []
    embed = llama_embedder("http://embed.test", server("flat", calls))
    embed_query(embed, "What is revenue?")
    assert calls == [[QUERY_PREFIX + "What is revenue?"]]
    assert QUERY_PREFIX == "Represent this sentence for searching relevant passages: "


def test_embedder_raises_on_server_error() -> None:
    client = httpx.Client(
        transport=httpx.MockTransport(lambda r: httpx.Response(500)), base_url="http://e"
    )
    embed = llama_embedder("http://e", client)
    with pytest.raises(httpx.HTTPStatusError):
        embed(["x"])
