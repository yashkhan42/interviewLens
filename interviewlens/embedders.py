"""Embedding backends.

A sentence-transformers embedder plus an optional cross-encoder reranker. Heavy
deps are imported lazily so importing this module stays cheap.
"""
from __future__ import annotations
from typing import List, Sequence, Tuple

import numpy as np


def normalize(mat: np.ndarray) -> np.ndarray:
    mat = np.asarray(mat, dtype="float32")
    if mat.ndim == 1:
        mat = mat.reshape(1, -1)
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return mat / norms


class SentenceTransformerEmbedder:
    """Semantic embedding backend. Swap the model name as you like."""

    name = "sentence-transformers"

    def __init__(self, model: str = "BAAI/bge-small-en-v1.5") -> None:
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model)

    def fit(self, texts: Sequence[str]) -> "SentenceTransformerEmbedder":
        return self  # nothing to fit

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        return np.asarray(
            self.model.encode(list(texts), normalize_embeddings=False),
            dtype="float32",
        )


class CrossEncoderReranker:
    """Optional second-stage reranker. Takes the top-N from vector search and
    rescores each (query, chunk) pair jointly - usually a precision win."""

    def __init__(self, model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2") -> None:
        from sentence_transformers import CrossEncoder

        self.model = CrossEncoder(model)

    def rerank(self, query: str, hits: List[Tuple]) -> List[Tuple]:
        if not hits:
            return hits
        pairs = [(query, chunk.text) for chunk, _ in hits]
        scores = self.model.predict(pairs)
        order = sorted(zip(hits, scores), key=lambda x: x[1], reverse=True)
        return [(chunk, float(score)) for (chunk, _), score in order]


def build_embedder(name: str = "sentence-transformers"):
    if name in ("st", "sentence-transformers"):
        return SentenceTransformerEmbedder()
    raise ValueError(f"unknown embedder: {name}")
