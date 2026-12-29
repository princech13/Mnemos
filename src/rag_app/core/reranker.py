"""
Cross-encoder reranker: rescores retrieved chunks against the query
"""
from typing import Dict, List

import numpy as np
import torch
from sentence_transformers import CrossEncoder

from .. import config


class Reranker:
    """Reorders retrieval candidates with a cross-encoder"""

    def __init__(self, model_name: str = None):
        self.model_name = model_name or config.RERANK_MODEL
        print(f"Loading reranker model: {self.model_name}")
        self.model = CrossEncoder(self.model_name)

    def rerank(self, query: str, results: List[Dict], top_k: int,
               min_score: float = 0.0) -> List[Dict]:
        """
        Rescore candidates and keep the best ones.

        Args:
            query: User query
            results: Candidate chunks (dicts with a 'text' key)
            top_k: Number of chunks to keep
            min_score: Drop chunks whose relevance (0-1) is below this

        Returns:
            Up to top_k chunks sorted by relevance, each with a 'rerank_score' in 0-1
        """
        if not results:
            return []

        logits = self.model.predict(
            [(query, r["text"]) for r in results],
            activation_fn=torch.nn.Identity(),
        )
        scores = 1 / (1 + np.exp(-np.asarray(logits, dtype=float)))

        ranked = sorted(
            ({**r, "rerank_score": float(s)} for r, s in zip(results, scores)),
            key=lambda r: r["rerank_score"],
            reverse=True,
        )
        return [r for r in ranked[:top_k] if r["rerank_score"] >= min_score]
