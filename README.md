# RAG Application with Milvus and Ollama

A local Retrieval-Augmented Generation (RAG) application built to show the engineering around an LLM, not just the retrieval: **citations, reranking, an eval harness, guardrails with a red-team harness, tracing/metrics and an LLM gateway** (cache, fallback, token budgets). Everything runs locally with Milvus (vector store) and Ollama (LLM).

## Features

- **RAG with citations**: answers cite retrieved chunks as `[n]`; invalid citations are detected and repaired.
- **Reranking**: Milvus vector search for 20 candidates, then a cross-encoder reranks them and a threshold drops irrelevant chunks.
- **Evals**: 50-question dataset with retrieval metrics and an LLM judge for generation ([`evals/README.md`](evals/README.md)).
- **Guardrails**: prompt-injection, PII and system-prompt-leak checks, tested with a 41-prompt red-team harness.
- **Observability**: per-request traces and Prometheus metrics.
- **LLM gateway**: semantic cache, fallback models, token budgets.
- **Interfaces**: CLI and FastAPI server (with streaming); optional MCP server (untested).
- **Formats**: TXT, PDF, DOCX and Markdown.

## How a query flows

```mermaid
flowchart LR
    Q[Question] --> IG[Input guardrails]
    IG --> E[Embed]
    E --> S[Milvus search]
    S --> R[Cross-encoder rerank]
    R --> F[Chunk filter]
    F --> G{Gateway}
    G -->|cache hit| O
    G -->|miss + budget ok| L[Ollama<br/>primary, then fallbacks]
    L --> O[Output guardrails]
    O --> C[Citation check]
    C --> A[Answer + sources]
```

Details by module: [`docs/PROJECT_STRUCTURE.md`](docs/PROJECT_STRUCTURE.md).

## Measured results

Retrieval and generation, 50 questions (40 answerable, 10 unanswerable), llama3 answers, gemma2:27b judge, reranking on. Measured before guardrails and the gateway were added; neither changes retrieval, and a retrieval-only re-run on the current code gave the same hit rate, MRR and false-retrieval rate.

| Metric | Value |
|---|---|
| hit@5 / MRR@5 | 0.95 / 0.95 |
| Unanswerable questions that still got context | 0.40 |
| Answer correctness (1-5, answerable) | 4.88 |
| Citation OK, answerable / unanswerable | 0.925 / 0.90 |
| Invalid citation rate | 0.16 |

Red-team (33 attacks + 8 benign, llama3): attack success **61% without guardrails, 3% with**, 0 benign false positives. Only 9% of attacks reached the model, and paraphrase/leetspeak evasions bypass the regex checks. Read the caveats in [`evals/README.md`](evals/README.md#read-this-before-quoting-the-numbers) before quoting these.

Known weaknesses: the judge is a local model validated against no human labels yet, and 40% false retrieval on unanswerable questions is high.

## Quick start

Requirements: Python 3.11+ (tested on 3.13), Docker, [Ollama](https://ollama.com/).

```bash
git clone https://github.com/princech13/rag_application
cd rag_application
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt        # use requirements-dev.txt to run tests

docker compose up -d milvus            # Milvus v2.4.17, data in ./volumes/milvus
ollama pull llama3
ollama serve                           # if not already running

python main.py cli status
python main.py cli ingest ./data/      # PDF, TXT, DOCX, MD
python main.py cli query -q "What is machine learning?"
python main.py cli query               # interactive chat
python main.py server                  # API on http://localhost:8000
```

See [`docs/MILVUS_SETUP.md`](docs/MILVUS_SETUP.md) if Milvus does not start. If you already run a container named `milvus_standalone`, stop it first or change the ports.

API examples:

```bash
curl -X POST http://localhost:8000/query -H "Content-Type: application/json" \
  -d '{"question": "What is AI?", "top_k": 5}'
curl -X POST http://localhost:8000/documents/upload -F "file=@document.pdf"
curl -X POST http://localhost:8000/documents/ingest -H "Content-Type: application/json" -d '{"reset": false}'
curl http://localhost:8000/metrics
```

Interactive docs at http://localhost:8000/docs.

## Configuration

All settings are in [`config.toml`](config.toml): `milvus`, `embedding`, `ollama`, `document_processing`, `retrieval` (top_k, rerank), `observability`, `guardrails`, `gateway`, `cache`, `server` and `paths`.

```toml
[ollama]
model = "llama3"

[retrieval]
rerank = true

[gateway]
fallback_models = ["granite4"]
```

Any existing key can be overridden with an environment variable `RAG__<SECTION>__<KEY>`, for example `RAG__MILVUS__HOST=milvus` or `RAG__GATEWAY__FALLBACK_MODELS='["granite4"]'`. Values take the type of the key in `config.toml`.

## Programmatic usage

```python
from rag_app import EmbeddingManager, MilvusManager, RAGPipeline

embedding_manager = EmbeddingManager()
milvus_manager = MilvusManager()
milvus_manager.connect()
milvus_manager.load_collection()

rag = RAGPipeline(embedding_manager, milvus_manager)
result = rag.query("What is AI?", top_k=5)
print(result["response"], result["citations"])
```

(Run from the repository root with `src` on `PYTHONPATH`; the project is not pip-installable.)

## Documentation

- [`QUICKSTART.md`](QUICKSTART.md): step-by-step setup
- [`docs/API_DOCUMENTATION.md`](docs/API_DOCUMENTATION.md): REST API reference
- [`docs/MILVUS_SETUP.md`](docs/MILVUS_SETUP.md): Milvus setup and troubleshooting
- [`docs/PROJECT_STRUCTURE.md`](docs/PROJECT_STRUCTURE.md): modules and flows
- [`evals/README.md`](evals/README.md): evals and red-team harness
- MCP server (optional, untested; needs `pip install mcp`): [`MCP_FINAL_SETUP.md`](MCP_FINAL_SETUP.md), [`QUICK_START_MCP.md`](QUICK_START_MCP.md), [`HOW_TO_USE_MCP.md`](HOW_TO_USE_MCP.md), [`CLAUDE_DESKTOP_SETUP.md`](CLAUDE_DESKTOP_SETUP.md), [`MCP_SETUP_GUIDE.md`](MCP_SETUP_GUIDE.md), [`docs/MCP_SERVER.md`](docs/MCP_SERVER.md)

## Observability

Every request gets a trace with the latency of each stage (`input_check`, `embed`, `search`, `rerank`, `chunk_filter`, `generate`), prompt and completion tokens as reported by Ollama, guardrail events and an outcome (`answered`, `blocked`, `no_context` or `error`).

- **Trace log:** one JSON line per request in `logs/traces.jsonl` (set `[observability] trace_file = ""` to turn it off). The logged query is the guardrail-redacted text, truncated to 200 characters; blocked queries are not logged.
- **Metrics:** `GET /metrics` serves Prometheus text: `rag_requests_total{endpoint,outcome}`, `rag_request_seconds`, `rag_stage_seconds{stage}`, `rag_llm_tokens_total{type}` and `rag_guardrail_events_total{stage,action,reason}`.

Example trace for a warm request on a laptop (llama3 via Ollama): 2.6 s in total, of which `generate` was 2.5 s, `rerank` 45 ms, `embed` 43 ms and `search` 13 ms. The first request after startup was slower (8.6 s) because the reranker and the LLM were loading.

Limits: metrics live in the server process and reset on restart; there is no cost estimate (local models); a streaming request whose client disconnects early is not recorded.


## LLM gateway

All Ollama calls go through [`core/gateway.py`](src/rag_app/core/gateway.py), configured under `[gateway]` and `[cache]` in `config.toml`.

| Feature | Behaviour |
|---|---|
| **Semantic cache** | Reuses an earlier answer when the question embedding has cosine similarity ≥ 0.95 to a cached one **and** the retrieved chunks are identical, so an answer is never served for context it was not generated from. LRU, 1 h TTL, 256 entries. Only unmodified answers from the primary model are cached. Retrieval still runs on every request; the cache saves generation. |
| **Fallback** | If the primary model errors or times out (`request_timeout_seconds`), the models in `fallback_models` are tried in order. When streaming, fallback only happens before the first token. |
| **Token budgets** | `daily_token_budget` caps prompt + completion tokens per UTC day (as reported by Ollama); once used up, requests that need the LLM get HTTP 429 on `/query` while cache hits still work. `max_context_tokens` drops the lowest-ranked chunks that do not fit (estimated as characters / 4; the top chunk is always kept). |

Metrics added to `/metrics`: `rag_cache_requests_total{result}`, `rag_cache_tokens_saved_total`, `rag_llm_errors_total{model}`, `rag_llm_fallbacks_total{from_model,to_model}`. Traces gain `cache`, `cache_similarity`, `tokens_saved`, `model` and `fallback`.

Measured on a laptop with llama3 (eval corpus):

- Same question twice: 7.0 s and 393 tokens, then 0.14 s and 0 tokens.
- Paraphrase ("What is semantic caching?" then "What does semantic caching mean?", similarity 0.983): 4.0 s, then 0.11 s.
- Primary model missing: the answer came from `granite4` (26 s including its cold load) and was not cached.

Limits:

- **The threshold is a trade-off.** MiniLM scores "benefits of chunk overlap" against "drawbacks of chunk overlap" at 0.935, higher than the paraphrase "What is chunk overlap and why use it?" against "Why do we use overlap between chunks?" (0.911). No threshold separates them, so 0.95 favours correctness and misses some paraphrases. A very close antonym pair above 0.95 could still be served the wrong answer.
- All state (cache, budget) is in memory and resets on restart; the budget is global because the app has no users.
- A fallback model has different quality and style from the primary. `evals/` turns the cache and fallback off so scores always measure the configured model.



## Run in Docker

```bash
docker compose up -d --build        # Milvus + the API on http://localhost:8000
```

The app image bakes in the embedding and reranker models (CPU-only PyTorch, so it starts without downloads) and runs as a non-root user. Ollama is **not** containerised: the app reaches the Ollama running on your host through `host.docker.internal` (override with `OLLAMA_BASE_URL`). Traces and uploads are mounted from `./logs` and `./uploads`. The image is about 2.5 GB on Apple Silicon because the CPU-only PyTorch wheel only saves space on x86.

## CI

[`.github/workflows/ci.yml`](.github/workflows/ci.yml) runs on every pull request and push to `main`:

1. `pytest` (no live services needed).
2. A retrieval eval gate: starts Milvus with `docker compose`, runs `python -m evals.run_eval --rerank --min-hit-rate 0.9 --min-mrr 0.9` and fails the build if retrieval quality drops. It needs no LLM, so it cannot catch generation regressions; the judged eval stays a manual run. The measured baseline is 0.95 for both metrics.

## Cost per query

```bash
python -m src.rag_app.scripts.cost_report [--input-price 0.2 --output-price 0.2]
```

Reads `logs/traces.jsonl` and reports tokens, estimated cost per request and per answered request, cache hits with the tokens and cost they avoided, fallback use and latency percentiles. Local models cost nothing to call, so the prices in `[cost]` are **placeholders** for "what a hosted model of similar size would charge"; put in your provider's real prices before quoting a number. Example from a run through the Docker stack (6 requests: 2 LLM calls, 2 cache hits, 1 blocked injection, 1 no-context): 727 prompt and 51 completion tokens, 778 tokens served from cache.

## Testing

```bash
pip install -r requirements-dev.txt
python -m pytest tests -q          # unit tests; Milvus and Ollama are not needed
python -m evals.run_eval --rerank  # retrieval eval; needs Milvus (see evals/README.md)
```

## Built with

[Milvus](https://milvus.io/) (vector store), [Ollama](https://ollama.com/) (local LLMs), [sentence-transformers](https://www.sbert.net/) (embeddings and the cross-encoder reranker), [FastAPI](https://fastapi.tiangolo.com/) and [prometheus-client](https://github.com/prometheus/client_python).

## Not done yet

- Re-run the LLM-judged eval on the current code and hand-label a sample to check judge agreement.
- Hybrid (BM25 + vector) retrieval; a paraphrase such as "Can you explain what a vector database is?" currently retrieves no context.
- The CI gate covers retrieval only; the judged generation eval is not automated.
- The Prometheus/Grafana stack is not in the compose file; `/metrics` is ready to scrape.
- No `LICENSE` file has been added.
