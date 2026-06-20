"""End-to-end retrieval: query understanding -> filtered search -> rerank.

A research question implies an intent and an audience (usually the participant,
not the moderator). The query-understanding step makes that explicit. With an API
key it's done by an LLM (llm.py); otherwise it falls back to the heuristic here.
"""
from __future__ import annotations
from typing import Dict, List, Optional, Tuple

from .index import VectorIndex
from .schema import SearchHit

# words that signal the researcher wants the participant voice
PARTICIPANT_CUES = {
    "user", "users", "participant", "participants", "they", "them",
    "people", "customer", "customers", "someone", "anyone", "folks", "respondents",
}


def heuristic_understand(question: str) -> Dict:
    tokens = set(question.lower().replace("?", " ").replace(",", " ").split())
    participant_only = bool(tokens & PARTICIPANT_CUES)
    return {
        "semantic_query": question,
        "participant_only": participant_only,
        "intent": "theme_search",
    }


def run_search(
    question: str,
    index: VectorIndex,
    embedder,
    k: int = 5,
    participant_only: Optional[bool] = None,
    reranker=None,
    llm=None,
    allow_role_filter: bool = True,
) -> Tuple[List[SearchHit], Dict]:
    """Returns (hits, query_spec).

    ``allow_role_filter`` is False for chunk strategies that can't attribute a
    chunk to a single speaker (i.e. naive chunking) - which is precisely the
    capability speaker-aware chunking unlocks.
    """
    spec = llm.understand_query(question) if llm is not None else heuristic_understand(question)

    po = spec.get("participant_only", False) if participant_only is None else participant_only
    po = po and allow_role_filter
    predicate = (lambda c: c.role == "participant") if po else None

    query_vec = embedder.encode([spec.get("semantic_query", question)])[0]
    pool = k * 4 if reranker is not None else k
    raw = index.search(query_vec, pool, predicate=predicate)
    if reranker is not None:
        raw = reranker.rerank(question, raw)[:k]
    else:
        raw = raw[:k]

    spec["participant_only_applied"] = po
    return [SearchHit(chunk=c, score=s) for c, s in raw], spec
