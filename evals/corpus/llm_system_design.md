# LLM system design: caching, routing and reliability

## Semantic caching

A semantic cache stores earlier answers keyed by the embedding of the question. When a new
question is similar enough to a stored one, the cached answer is returned without calling the
model. It saves cost and latency but can return a wrong answer if the similarity cut-off is set
too low.

## Prompt caching

Prompt caching, also called prefix caching, reuses the computation for a long prompt prefix that
repeats across requests, such as a large system prompt. It makes repeated calls cheaper and faster
without changing the answer.

## Model routing

A router sends easy questions to a small, cheap model and hard questions to a large model. The
saving depends on how well the router classifies difficulty, and a misrouted hard question gets a
weaker answer.

## Fallbacks

A fallback switches to a second model or provider when the first one fails or times out, so a
single outage does not take the feature down.

## Provider rate limits

When a provider replies with HTTP 429 the client has sent too many requests. The usual response is
to queue the work, retry after a delay and spread load across keys or regions instead of
retrying immediately.

## Token budgets

A token budget caps the tokens a single request, user or tenant may use. It protects against
runaway cost from very long inputs or a loop that keeps calling the model.

## LLM gateway

An LLM gateway is one layer in front of all model calls that holds the API keys and applies
routing, limits, caching and logging in a single place.

## Time to first token

Time to first token is the delay before the first word appears. With streaming, users feel this
number rather than the total generation time.
