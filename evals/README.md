# RAG evals

A small, reproducible evaluation harness for the RAG pipeline.

- `corpus/` – 12 short documents (about 32 chunks) ingested into a dedicated `rag_eval` Milvus collection (dropped on each run, so your real data is untouched). Several documents overlap in topic on purpose, so retrieval has to pick the right one.
- `dataset.jsonl` – 50 golden questions: `question`, `reference`, `expected_sources`, `answerable`. 40 are answerable (3 need two documents) and 10 are unanswerable, several of them near-topic. Unanswerable questions (`answerable: false`) test that nothing irrelevant is retrieved and, with `--judge`, that the model declines.
- `metrics.py` – hit rate, recall, MRR, nDCG (document-level relevance).
- `judge.py` – LLM-as-judge (faithfulness and correctness, 1-5) via Ollama, temperature 0.
- `run_eval.py` – runner, report and CI gate.

## Run

Needs Milvus and Ollama running.

```bash
# Retrieval metrics only (fast, no LLM)
python -m evals.run_eval

# Also generate answers and judge them
python -m evals.run_eval --judge

# Experiment with settings
python -m evals.run_eval --chunk-size 500 --chunk-overlap 100 --top-k 3 --threshold 0.35

# Rerank 20 candidates with a cross-encoder (compare against the same run without --rerank)
python -m evals.run_eval --rerank --threshold 0.1 --rerank-threshold 0.3

# Fail (exit 1) if quality drops - for CI
python -m evals.run_eval --min-hit-rate 0.9 --min-mrr 0.7
```

Each run prints a Markdown report and saves JSON (settings, per-question rows, aggregates) to `evals/results/`.

## Reading the metrics

| Metric | Meaning |
|---|---|
| `hit_rate@k` | Share of answerable questions with a relevant document in the top k |
| `mrr@k` | Mean of 1/rank of the first relevant result |
| `ndcg@k` | Rank-aware relevance, one reward per expected source |
| `false_retrieval_rate` | Unanswerable questions that still got context past the threshold (lower is better) |
| `faithfulness` | Judge: answer is supported by retrieved context |
| `correct_abstention` | Judge: on unanswerable questions, the model declines instead of inventing |

The similarity threshold trades hit rate against false retrieval; sweep it with `--threshold`.

With `--judge`, answers are generated for all questions first and judged afterwards, so Ollama loads each model once. A 27B judge such as `gemma2:27b` still takes about 15 minutes for 50 questions on a laptop.

## Caveats

- The judge is the same local model by default; validate it against a few human labels before trusting absolute scores (use `--judge-model` to separate them).
- Relevance is document-level, so a hit does not prove the right passage was retrieved.
- The corpus is small; grow `dataset.jsonl` before drawing conclusions from small metric differences.

Unit tests for the harness: `python -m pytest tests/test_evals.py`.
