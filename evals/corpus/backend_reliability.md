# Backend reliability for AI features

Every AI feature is still an API, a database and a queue, so ordinary backend reliability applies.

## Rate limiting

A token bucket gives each user a bucket that refills at a steady rate. A request spends one token
and is rejected with HTTP 429 when the bucket is empty, which allows short bursts but caps the
average rate. A sliding window instead counts requests in the last fixed period.

## Idempotency

An operation is idempotent when doing it twice has the same effect as doing it once. Clients send
an idempotency key with a request so that a retry after a network failure does not create a
duplicate record or charge.

## Retries and backoff

Failed calls should be retried with exponential backoff, which doubles the wait after each failure.
Adding random jitter stops many clients from retrying at the same moment and overloading a server
that is trying to recover.

## Timeouts

Every call to a dependency needs a timeout so that one slow service cannot hold requests open
forever and exhaust the worker pool.

## Background jobs and queues

Slow work such as ingesting a large document should run in a background job. A message queue hands
the job to a worker, and the API returns immediately with a job identifier that the client can poll.

## Server-sent events

Server-sent events (SSE) keep one HTTP connection open and push text to the browser as it is
generated. They are simpler than WebSockets when data only flows from server to client, which makes
them the usual choice for streaming model output.

## Structured logging and metrics

Structured logs write each event as JSON with fields such as a request identifier, so they can be
searched. Metrics such as error rate and p95 latency feed alerts that tell the team about a problem
before users do.
