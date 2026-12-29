# Evaluating RAG systems

RAG quality is measured in two layers: retrieval and generation. Measuring them
separately shows which layer is responsible when an answer is wrong.

## Retrieval metrics

- Hit rate at k: the share of questions where at least one relevant document appears in
  the top k results.
- Recall at k: the fraction of all relevant documents found in the top k.
- Mean reciprocal rank (MRR): the average of 1 divided by the rank of the first relevant
  result. A first-place hit scores 1.0 and a third-place hit scores 0.33.
- nDCG: a rank-aware score that rewards placing relevant results near the top.

## Generation metrics

- Faithfulness (also called groundedness): every claim in the answer is supported by the
  retrieved context.
- Answer relevance: the answer addresses the question that was asked.
- Context precision: the share of retrieved chunks that were actually useful.

## LLM-as-judge

A language model can grade answers against a reference using a fixed rubric. Judge
scores should be validated against a small set of human labels, because judges can
favour long answers and can disagree with people. Setting the temperature to 0 makes
judge scores more repeatable.

## Golden datasets

A golden dataset is a fixed list of questions with expected answers and expected
source documents. It should include unanswerable questions, to test that the system
declines instead of inventing an answer. Running it on every change catches regressions.
