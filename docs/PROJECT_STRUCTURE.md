# Project Structure

```
rag_application/
├── main.py                      # Entry point: `python main.py cli|server`
├── config.toml                  # All settings (see "Configuration")
├── requirements.txt             # Runtime dependencies
├── requirements-dev.txt         # Runtime + pytest
├── Dockerfile                   # App image (CPU torch, models baked in)
├── docker-compose.yml           # Milvus standalone + the app
├── .github/workflows/ci.yml     # pytest + retrieval eval gate
├── docker/milvus/embedEtcd.yaml # Embedded etcd settings for Milvus
├── src/rag_app/
│   ├── config.py, config_loader.py   # config.toml loading
│   ├── server.py                # FastAPI app (/query, /upload, /metrics, ...)
│   ├── cli.py                   # Interactive CLI
│   ├── mcp_server.py            # Optional MCP server (needs `mcp`, untested)
│   ├── core/
│   │   ├── document_processor.py  # Load + chunk TXT/PDF/DOCX/MD
│   │   ├── embedding_manager.py   # sentence-transformers embeddings
│   │   ├── milvus_manager.py      # Collection, insert, vector search
│   │   ├── reranker.py            # Cross-encoder reranking
│   │   ├── guardrails.py          # Input/output checks, injection + PII handling
│   │   ├── gateway.py             # Semantic cache, fallback models, token budgets
│   │   ├── observability.py       # Traces (JSONL) + Prometheus metrics
│   │   ├── citations.py           # [n] citation parsing and repair
│   │   └── rag_pipeline.py        # Orchestrates the query flow
│   └── scripts/                 # ingest.py, query.py, cost_report.py (cost from traces)
├── evals/                       # Retrieval/generation evals and red-team harness
│   ├── dataset.jsonl            # 50 questions (40 answerable, 10 not)
│   ├── corpus/                  # Eval documents
│   ├── redteam.jsonl            # Attack cases
│   ├── run_eval.py, run_redteam.py, judge.py, metrics.py
│   └── README.md
├── tests/                       # pytest suite (no live services needed)
├── scripts/                     # start_milvus.sh, stop_milvus.sh
├── examples/example_usage.py
└── docs/                        # This file, Milvus setup, API and MCP docs
```

## Query flow

```
question
  → input guardrails
  → embed → Milvus search (top-N candidates)
  → cross-encoder rerank → chunk filter (rerank threshold)
  → gateway: semantic cache lookup → token budget check
  → Ollama (primary model, fallback models on failure/timeout)
  → output guardrails → citation parsing/repair
  → answer + sources, trace written, metrics updated
```

## Ingestion flow

```
documents → DocumentProcessor (chunks) → EmbeddingManager → MilvusManager
```

## Configuration

Everything is configured in `config.toml` (sections: `milvus`, `embedding`,
`ollama`, `document_processing`, `retrieval`, `observability`, `guardrails`,
`gateway`, `cache`, `cost`, `server`, `paths`). Any key can be overridden with
`RAG__<SECTION>__<KEY>` environment variables. There is no `.env` or `setup.py`;
the project runs from the repository root.

## Testing

```bash
pip install -r requirements-dev.txt
python -m pytest tests -q
```

Tests mock Milvus and Ollama. Live evals are described in
[`evals/README.md`](../evals/README.md).
