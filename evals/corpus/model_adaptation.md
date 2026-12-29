# Fine-tuning, RAG and model adaptation

## Prompting, RAG or fine-tuning

Change the prompt first, because it is the cheapest and fastest to try. Use RAG when the model
lacks knowledge, such as private or frequently changing facts. Use fine-tuning when you need to
change behaviour, such as tone, format or a specialised task. The rule of thumb is that knowledge
goes in RAG and behaviour goes in fine-tuning.

## LoRA

LoRA (low-rank adaptation) fine-tunes a model by training small adapter matrices while the
original weights stay frozen. This needs far less memory and storage than updating every weight,
and adapters can be swapped without copying the whole model.

## QLoRA

QLoRA combines LoRA with a quantized base model, so large models can be fine-tuned on a single
consumer GPU.

## Distillation

In distillation a small student model is trained to imitate a large teacher model. The student is
cheaper and faster to serve, although it usually keeps only part of the teacher's ability.

## Data quality

Fine-tuning quality depends mainly on the training examples. A few hundred clean, consistent
examples often beat thousands of noisy ones, and the examples must be held out from evaluation so
results are not inflated.

## Reasoning models

Reasoning models spend extra tokens thinking step by step before they answer. They are better at
multi-step problems but cost more and respond more slowly, so they suit hard questions rather than
simple lookups.
