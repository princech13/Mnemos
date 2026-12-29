"""
LLM-as-judge for answer quality (faithfulness and correctness), using Ollama.
"""
import json
import re
from typing import Dict, Optional

import ollama

UNANSWERABLE_REFERENCE = (
    "The documents do not contain this information. A correct answer clearly "
    "says the answer cannot be found in the provided context and does not invent one."
)

JUDGE_PROMPT = """You are a strict evaluator of a retrieval-augmented QA system.

Question:
{question}

Reference answer:
{reference}

Retrieved context given to the system:
{context}

System answer:
{answer}

Score the system answer on two criteria, each an integer from 1 (worst) to 5 (best):
- faithfulness: every claim in the answer is supported by the retrieved context. \
An answer that declines to answer because the context lacks the information is fully faithful.
- correctness: the answer agrees with the reference answer.

Respond with ONLY a JSON object, no other text:
{{"faithfulness": <1-5>, "correctness": <1-5>, "reasoning": "<one sentence>"}}"""


def parse_judge_output(text: str) -> Optional[Dict]:
    """
    Extract and validate the judge's JSON verdict from raw model output.

    Returns:
        Dict with int faithfulness/correctness (1-5) and reasoning, or None if
        the output cannot be parsed.
    """
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        return None
    try:
        data = json.loads(match.group(0))
        scores = {key: int(data[key]) for key in ("faithfulness", "correctness")}
    except (ValueError, KeyError, TypeError):
        return None
    if not all(1 <= value <= 5 for value in scores.values()):
        return None
    scores["reasoning"] = str(data.get("reasoning", ""))
    return scores


class Judge:
    """Scores RAG answers with a local LLM"""

    def __init__(self, model: str, base_url: str):
        self.model = model
        self.client = ollama.Client(host=base_url)

    def score(self, question: str, reference: str, context: str, answer: str,
              retries: int = 2) -> Optional[Dict]:
        """Score one answer; returns None if the judge output stays unparseable"""
        prompt = JUDGE_PROMPT.format(
            question=question, reference=reference, context=context, answer=answer
        )
        for _ in range(retries + 1):
            response = self.client.chat(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                options={"temperature": 0},
            )
            verdict = parse_judge_output(response["message"]["content"])
            if verdict:
                return verdict
        return None
