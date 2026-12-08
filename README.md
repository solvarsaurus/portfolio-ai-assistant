<p align="center">
  <img src="docs/assets/logo.jpg" alt="Logo: the letter S with an ESP32 board, wires and an SSD" width="180">
</p>

<h1 align="center">AI Assistant</h1>

<p align="center">
  <b>Ask questions about the 10-K filings of US companies. Every answer cites the exact filing section, and code checks each citation.</b>
</p>

<p align="center">
  <img alt="Python 3.13" src="https://img.shields.io/badge/python-3.13-3776AB?logo=python&logoColor=white">
  <img alt="PostgreSQL 17 + pgvector" src="https://img.shields.io/badge/postgres-17%20%2B%20pgvector-4169E1?logo=postgresql&logoColor=white">
  <img alt="FastAPI" src="https://img.shields.io/badge/api-FastAPI-009688?logo=fastapi&logoColor=white">
  <img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-green">
  <img alt="Status: in development" src="https://img.shields.io/badge/status-in%20development-orange">
</p>

> **Status: in development.** The search, answer, citation-check and API code is built and tested against fixtures. The filing download, the full index, the live demo and the published evaluation come next. No accuracy number is claimed until the evaluation is run.

## What this is

A retrieval-augmented generation (RAG) system over annual reports (Form 10-K) from SEC EDGAR. A visitor asks a question, picks up to 5 companies and up to 3 fiscal years, and gets a short answer with numbered citations. Each citation points to one passage of one filing section (for example *Item 1A. Risk Factors*).

The design goal is an answer you can check:

- **No framework.** Plain Python, one datastore (PostgreSQL with pgvector and full-text search).
- **Hybrid retrieval.** Vector search and keyword search, merged with reciprocal rank fusion.
- **Citations checked in code.** An answer whose markers do not point to retrieved passages is not shown as a cited answer.
- **Fixed refusal.** When the filings do not hold the answer, the reply is exactly `Not found in the indexed filings.`
- **Budgets.** A daily token budget for the LLM, stored in the database, and a request guard (body size, per-IP rate limit).
- **Measured.** Retrieval recall and MRR per search mode, an answer evaluation, and an LLM judge calibrated against human grades.

## How it works

```mermaid
flowchart LR
  subgraph Build["Index build (offline, once)"]
    A[EDGAR 10-K HTML] --> B[Strip to text, split at Item headings]
    B --> C["Chunks of ~400 tokens inside one Item"]
    C --> D[Embed: bge-small-en-v1.5]
    D --> E[(PostgreSQL: pgvector + full-text)]
  end
  subgraph Ask["Question (online)"]
    Q[Question + filters] --> G[Request guard]
    G --> H{Cached?}
    H -- yes --> R[Answer]
    H -- no --> I[Embed the question]
    I --> J["Hybrid search: top 20 vector + top 20 keyword, RRF k=60"]
    J --> K["Context up to 2500 tokens"]
    K --> L["LLM: JSON answer with [n] markers"]
    L --> M{Every marker points to a passage?}
    M -- yes --> N[Store in cache] --> R
    M -- no --> O[No cited answer]
  end
  E -.-> J
```

## Tech stack

| Part | Choice |
|---|---|
| Language | Python 3.13 |
| API | FastAPI, Pydantic v2, one uvicorn worker |
| Datastore | PostgreSQL 17 + pgvector 0.8 (HNSW index, iterative scan for filtered queries) and Postgres full-text search |
| Embeddings | bge-small-en-v1.5 (384 dimensions) served by llama.cpp |
| LLM | Groq, `openai/gpt-oss-120b`, JSON output |
| Token counts | tiktoken `o200k_base` |
| Tests | pytest against a real PostgreSQL, dependency injection, no monkeypatching |
| Quality gate | ruff, ruff format, pyright, pytest |

## What exists today

| Area | Module | State |
|---|---|---|
| Filing parser: strip iXBRL noise, split at Item headings after the table of contents | `ingest/parse.py` | Built, tested |
| Chunking inside one Item, with character offsets back into the filing | `ingest/chunk.py` | Built, tested |
| Embedding client (llama.cpp server, batching, query prefix) | `filings/embed.py` | Built, tested |
| Hybrid retrieval and context fill | `filings/retrieve.py` | Built, tested |
| Groq client with a durable daily token budget | `filings/llm.py` | Built, tested |
| Prompt, cache key, citation checks, nearest cached questions | `filings/answer.py`, `filings/cache.py` | Built, tested |
| HTTP API, request guard, refusal rules | `filings/api.py`, `filings/guard.py` | Built, tested |
| Evaluation: retrieval metrics, answer eval, judge calibration | `eval/` | Built, tested on a fixture corpus |
| EDGAR download and the full index build | `ingest/` | Next |
| Web UI, deployment, published results | | Planned |

## Run the tests

Needs Python 3.13 and Docker.

```bash
python3.13 -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env          # the tests need only TEST_DATABASE_URL
make db-up                    # PostgreSQL 17 + pgvector on 127.0.0.1:5433
make check                    # ruff, ruff format, pyright, pytest
```

`python -m eval.retrieval --fixture` runs the retrieval evaluation on a small built-in corpus of made-up companies. It needs no model and no API key.

## Repository layout

```text
filings/   API, retrieval, answer checks, cache, LLM client, guard, schema
ingest/    10-K parsing and chunking (index build)
eval/      retrieval and answer evaluation, fixture corpus
tests/     pytest suite (real PostgreSQL)
```

## Data

SEC EDGAR filings are public. The tool identifies itself to EDGAR with a contact User-Agent and stays under 10 requests per second, as the SEC asks. Downloaded filings and raw evaluation outputs stay outside the repository.

## License

MIT. Personal portfolio project by Andrew Senra.
