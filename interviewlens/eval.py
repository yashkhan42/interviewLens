"""Retrieval eval harness.

Relevance is labelled at the turn level in data/gold/eval_queries.json. A chunk
covers a relevant turn if any turn it draws from is in the gold set. Metrics:

  * recall@k      - of the relevant turns, how many the top-k surfaced
  * mrr           - 1 / rank of the first chunk surfacing any relevant turn
  * precision@k   - of all the turns the returned chunks make you read, what
                    fraction are relevant. A naive window spans many turns, so
                    a relevant hit still buries the quote; a speaker-aware hit
                    is the quote.

Compares naive chunking against speaker-aware. Only the speaker-aware config can
filter to the participant voice (naive chunks have no single speaker).
"""
from __future__ import annotations
import statistics
from dataclasses import dataclass
from typing import Dict, List, Set, Tuple

from .chunking import CHUNKERS
from .embedders import build_embedder
from .index import VectorIndex
from .schema import Interview
from .search import run_search


@dataclass
class EvalConfig:
    name: str
    chunker: str                 # key into CHUNKERS
    embedder: str = "sentence-transformers"
    allow_role_filter: bool = False


def _pairs(chunk) -> Set[Tuple[str, int]]:
    return {(chunk.interview_id, ti) for ti in chunk.turn_indices}


def evaluate(cfg: EvalConfig, interviews: List[Interview], gold: List[Dict], k: int = 5) -> Dict:
    chunks = CHUNKERS[cfg.chunker](interviews)
    embedder = build_embedder(cfg.embedder)
    index = VectorIndex().build(chunks, embedder)

    recalls, rrs, precs = [], [], []
    for g in gold:
        relevant: Set[Tuple[str, int]] = {(r[0], r[1]) for r in g["relevant"]}
        hits, _ = run_search(
            g["query"], index, embedder, k=k,
            reranker=None, llm=None, allow_role_filter=cfg.allow_role_filter,
        )
        covered: Set[Tuple[str, int]] = set()
        surfaced: Set[Tuple[str, int]] = set()   # every turn the user is made to read
        first_rank = None
        for rank, h in enumerate(hits, start=1):
            chunk_turns = _pairs(h.chunk)
            surfaced |= chunk_turns
            overlap = chunk_turns & relevant
            if overlap:
                if first_rank is None:
                    first_rank = rank
                covered |= overlap
        recalls.append(len(covered) / len(relevant) if relevant else 0.0)
        rrs.append(1.0 / first_rank if first_rank else 0.0)
        precs.append(len(surfaced & relevant) / len(surfaced) if surfaced else 0.0)

    return {
        f"recall@{k}": round(statistics.mean(recalls), 3),
        "mrr": round(statistics.mean(rrs), 3),
        f"precision@{k}": round(statistics.mean(precs), 3),
        "n_queries": len(gold),
        "n_chunks": len(chunks),
    }
