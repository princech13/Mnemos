# Deploying and serving models

## API or self-hosting

Using a provider API means paying per token and running no hardware. Self-hosting means running
your own GPUs, which has a fixed cost whether or not traffic arrives. The break-even point depends
on request volume: at low volume the API is cheaper, and at high steady volume self-hosting can
win.

## vLLM

vLLM is an open-source engine for serving language models. It uses continuous batching, which adds
new requests to a batch that is already running instead of waiting for it to finish, and
PagedAttention, which stores the KV cache in small pages so GPU memory is not wasted.

## Quantization

Quantization stores each weight in fewer bits, for example 8-bit or 4-bit instead of 16-bit. It
reduces memory so a larger model fits on a smaller GPU, at the price of a small drop in quality.

## GPU memory

The memory a model needs is roughly its weights plus the KV cache. A long context or many
simultaneous users makes the KV cache grow and can run the GPU out of memory even when the weights
fit.

## Local models

Tools such as Ollama and llama.cpp run quantized models in the GGUF format on a laptop. They are
good for development and private data, but a single machine serves few users at a time.

## Autoscaling and cold starts

Autoscaling adds or removes GPUs as load changes. Scaling from zero causes a cold start, because
loading the model weights takes time before the first request can be answered.

## Safe rollouts

A canary release sends a new model to a small share of users first. Shadow traffic copies real
requests to the new model without showing its answers, so quality can be compared safely. Recording
the model version with each answer shows which model produced it.

## Drift monitoring

Drift monitoring watches for changes in the input questions or in answer quality over time, and
raises an alert before users notice.

## Latency targets

A latency service level objective states a target such as the 95th percentile of time to first
token staying under a set number of milliseconds.
