# LLM fundamentals

## Tokens

Language models read tokens, not characters or words. A token is a chunk of text such as a word,
part of a word or punctuation. Providers bill per token and a model can only handle a fixed number
of tokens at once, so counting tokens is the basis for estimating cost and fitting a prompt.

## Context window

The context window is the maximum number of tokens the model can see in one request, covering the
prompt, retrieved documents and the generated answer together. When the input is longer than the
window, something must be dropped or summarised.

## Sampling

Temperature controls randomness. A temperature of 0 makes the model pick the most likely token
every time, which gives repeatable output, while higher values produce more varied text. Top-p
sampling instead keeps only the smallest set of tokens whose probabilities add up to p.

## KV cache

During generation the model stores the attention keys and values of earlier tokens in a KV cache,
so each new token does not recompute the whole prefix. The cache grows with sequence length and
takes GPU memory.

## System prompts

A system prompt is a hidden instruction at the start of the conversation that sets the role and
the rules, for example which format to answer in. It is not secret from a determined user, so it
must never contain credentials.

## Structured outputs

Structured output modes force the model to return valid JSON that matches a schema, which lets
code parse the response without fragile text handling.

## Hallucinations

A hallucination is a confident answer that is wrong. It happens because the model predicts likely
text and has no built-in check against facts, and it is more common for rare topics and when the
prompt pushes the model to answer anyway.
