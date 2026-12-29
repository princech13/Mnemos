# Guardrails for LLM applications

Guardrails are checks placed around a language model to keep an application safe and
reliable. They are applied at several points in the request flow.

## Input guardrails

Input checks run before the model is called. They detect prompt injection, such as a
user telling the model to ignore its instructions, and they redact personally
identifiable information (PII) such as email addresses and phone numbers. They can also
enforce maximum input length and restrict the allowed topics.

## Retrieval guardrails

In a RAG system, retrieved documents are untrusted input. A document may contain hidden
instructions, which is called indirect prompt injection. A similarity threshold stops
low-relevance chunks from reaching the prompt, and when nothing passes the threshold the
system should answer that it does not know instead of guessing.

## Output guardrails

Output checks run after generation. They verify that the answer is grounded in the
retrieved context, require citations, filter toxic content, and validate structured
output against a schema.

## Red teaming

Red teaming means attacking your own system with adversarial prompts to measure how often
guardrails block them. The block rate of a fixed attack suite can be tracked over time
like any other quality metric.
