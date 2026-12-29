# AI application security

## OWASP Top 10 for LLM applications

The OWASP Top 10 for LLM applications is a standard list of the main risks, including prompt
injection, sensitive information disclosure, supply chain weaknesses, data and model poisoning,
excessive agency and unbounded consumption. It is a useful checklist for a security review.

## Excessive agency and least privilege

Excessive agency means an agent has more power than its task needs. The fix is least privilege:
give each tool the minimum permissions, use read-only credentials where possible, and run code
tools in a sandbox that isolates them from the rest of the system.

## Agent authorization

An agent should act with the permissions of the user who invoked it, not with a powerful shared
service account. Otherwise a user can make the agent read data they are not allowed to see.

## RAG access control

In a RAG system, retrieval must respect document permissions. Each chunk stores who may read it,
and the search filters by the caller's identity before ranking, because a model that sees a
restricted chunk can repeat it in the answer.

## Data poisoning

Data poisoning means an attacker plants bad content in the training data or in the documents that
get retrieved, so that the model repeats false or harmful statements. Reviewing sources before
ingestion reduces the risk.

## Secrets management

API keys belong in a secrets manager or environment variables, never in prompts, code or
documents, because anything placed in a prompt can leak in an answer.

## Audit logs

An audit log records who did what, when, and through which tool. It makes it possible to
investigate an incident and to prove that an approval was given.

## Abuse and cost attacks

Scraping and cost attacks send large volumes of expensive requests. Per-user rate limits and token
budgets keep a single caller from running up the bill.

## Content moderation

Content moderation filters harmful text on the way in and out, using a classifier or a moderation
service, and is a separate layer from checking groundedness.
