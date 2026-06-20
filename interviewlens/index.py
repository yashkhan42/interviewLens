"""A small in-memory cosine index with metadata filtering.

Kept dependency-free so it runs anywhere. At larger scale you'd swap this for a
vector DB; the build + filtered-search interface stays the same. The speaker-role
filter is part of the search, not a post-filter.
"""
from __future__ import annotations
from typing import Callable, List, Optional, Tuple

import numpy as np

from .embedders import normalize
from .schema import Chunk

Predicate = Callable[[Chunk], bool]


class VectorIndex:
    def __init__(self) -> None:
        self.chunks: List[Chunk] = []
        self.mat: Optional[np.ndarray] = None

    def build(self, chunks: List[Chunk], embedder) -> "VectorIndex":
        self.chunks = list(chunks)
        vecs = embedder.encode([c.text for c in self.chunks])
        self.mat = normalize(np.asarray(vecs, dtype="float32"))
        return self

    def search(
        self,
        query_vec: np.ndarray,
        k: int,
        predicate: Optional[Predicate] = None,
    ) -> List[Tuple[Chunk, float]]:
        if self.mat is None:
            raise RuntimeError("index not built")
        q = normalize(query_vec)[0]
        sims = self.mat @ q
        order = np.argsort(-sims)
        out: List[Tuple[Chunk, float]] = []
        for i in order:
            chunk = self.chunks[int(i)]
            if predicate is not None and not predicate(chunk):
                continue
            out.append((chunk, float(sims[int(i)])))
            if len(out) >= k:
                break
        return out
