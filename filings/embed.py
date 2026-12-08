"""Client for a llama.cpp server that embeds text with bge-small-en-v1.5."""

import math
from collections.abc import Callable

import httpx

Embedder = Callable[[list[str]], list[list[float]]]

QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
BATCH = 32


def _normalize(v: list[float]) -> list[float]:
    norm = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / norm for x in v]


def llama_embedder(base_url: str, client: httpx.Client) -> Embedder:
    url = base_url.rstrip("/") + "/embedding"

    def embed(texts: list[str]) -> list[list[float]]:
        out: list[list[float]] = []
        for i in range(0, len(texts), BATCH):
            response = client.post(url, json={"content": texts[i : i + BATCH]})
            response.raise_for_status()
            rows = sorted(response.json(), key=lambda r: r["index"])
            for row in rows:
                v = row["embedding"]
                # Pooled output is [[...]] on newer llama.cpp builds, [...] on older ones.
                out.append(_normalize(v[0] if v and isinstance(v[0], list) else v))
        return out

    return embed


def embed_query(embedder: Embedder, q: str) -> list[float]:
    return embedder([QUERY_PREFIX + q])[0]
