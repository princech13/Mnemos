# LLMOps practices

LLMOps applies operational discipline to applications built on language models.

## Observability

Each request should be traced end to end, with a span for embedding, retrieval, prompt
construction and generation. Useful measurements are latency percentiles (p50 and p95),
token counts, error rate, and the share of queries where retrieval returned nothing.

## Versioning

Prompts, models, embedding models and chunking settings all change behaviour, so each
should be versioned and recorded with every request. Changing the embedding model
requires re-indexing every document, because vectors from different models are not
comparable.

## Evaluation in CI

An evaluation suite should run in continuous integration. The build fails when a metric
such as hit rate or faithfulness drops below an agreed threshold, which prevents silent
quality regressions when prompts or models are changed.

## Feedback loops

User thumbs-up and thumbs-down ratings should be logged. Failed or downvoted queries are
reviewed and added to the golden dataset so that the same mistake is caught in future.

## Cost and latency control

Caching repeated queries, setting timeouts, retrying with exponential backoff, and
falling back to a smaller model when the primary model is unavailable all keep an
application fast and affordable.
