# Retrieval-Augmented Generation (RAG) basics

RAG combines a retriever with a language model. At query time the system embeds the
user question, searches a vector database for the most similar document chunks, and
places those chunks in the prompt so the model can answer from them instead of from
its memory alone.

## Why use RAG

RAG reduces hallucination because answers are grounded in retrieved text. It also lets
a system use private or fresh data without retraining the model, and it allows answers
to cite their sources.

## Chunking

Documents are split into chunks before embedding. Chunks that are too large dilute the
embedding and waste prompt space, while chunks that are too small lose context. A common
starting point is 500 to 1000 characters with an overlap of 10 to 20 percent, so that
sentences cut at a boundary still appear whole in a neighbouring chunk.

## Retrieval improvements

Hybrid search combines keyword matching (BM25) with dense vector search and merges the
rankings with reciprocal rank fusion. A cross-encoder reranker can then rescore the top
20 candidates and keep the best 5. Maximal marginal relevance (MMR) reduces redundancy
among the returned chunks.
