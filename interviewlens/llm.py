"""LLM layer (OpenAI) - optional, used when OPENAI_API_KEY is set.

  * understand_query  - turn a research question into a retrieval spec (JSON)
  * synthesize_themes - group retrieved quotes into themes; the model may only
                        cite evidence by number, and we check for citations that
                        point outside the evidence list.

Model is set via the OPENAI_MODEL env var.
"""
from __future__ import annotations
import json
import os
import re
from typing import Dict, List, Tuple

from .schema import SearchHit

DEFAULT_MODEL = os.environ.get("OPENAI_MODEL", "gpt-4o-mini")


def _client():
    from openai import OpenAI

    return OpenAI()  # reads OPENAI_API_KEY from env


def available() -> bool:
    return bool(os.environ.get("OPENAI_API_KEY"))


def _chat(system: str, user: str, model: str, max_tokens: int) -> str:
    msg = _client().chat.completions.create(
        model=model,
        max_tokens=max_tokens,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
    )
    return (msg.choices[0].message.content or "").strip()


def understand_query(question: str, model: str = DEFAULT_MODEL) -> Dict:
    system = (
        "You convert a UX researcher's question into a retrieval spec for searching "
        "interview transcripts with a dense embedding model. Output ONLY a JSON object, "
        "no prose, no code fences, with keys: "
        "semantic_query (string), participant_only (boolean), intent (short string).\n"
        "semantic_query must describe the CONTENT to retrieve in plain positive terms — "
        "the feelings/topics the matching quotes would actually contain. Embedding models "
        "ignore negations and comparatives ('not', 'least', 'except'), so never echo them. "
        "Rewrite the negative/comparative side of the question into the sentiment it implies. "
        "Examples: 'what do users love least' -> 'frustrations, complaints, dislikes, pain points'; "
        "'what are people not asking for' -> 'feature requests, integration wishes, asks'; "
        "'where were users happiest' -> 'delight, praise, what they love'. "
        "participant_only is true when the question is about what participants/users said or "
        "felt rather than the moderator."
    )
    raw = _chat(system, question, model, max_tokens=300)
    raw = re.sub(r"^```(?:json)?", "", raw).strip()
    raw = re.sub(r"```$", "", raw).strip()
    try:
        spec = json.loads(raw)
        spec.setdefault("semantic_query", question)
        spec.setdefault("participant_only", True)
        spec.setdefault("intent", "theme_search")
        return spec
    except json.JSONDecodeError:
        return {"semantic_query": question, "participant_only": True, "intent": "theme_search"}


def synthesize_themes(
    question: str, hits: List[SearchHit], model: str = DEFAULT_MODEL
) -> Tuple[str, List[int]]:
    """Returns (markdown_summary, invalid_citation_numbers).

    invalid list should always be empty; if it isn't, the synthesis cited
    something we never gave it and the UI should flag the result.
    """
    if not hits:
        return "No evidence retrieved for this question.", []

    evidence = "\n".join(
        f'[{i + 1}] ({h.citation()}) "{h.chunk.text}"' for i, h in enumerate(hits)
    )
    system = (
        "You are a UX research analyst. Using ONLY the evidence quotes provided, "
        "identify the key themes that answer the question. Group related points "
        "into 2-5 named themes. After every claim, cite the supporting evidence "
        "number(s) in brackets like [2] or [3][5]. Never invent quotes, never "
        "paraphrase beyond what the evidence supports, and never cite a number "
        "that is not in the evidence list. If the evidence does not answer the "
        "question, say so plainly instead of guessing."
    )
    user = f"Question: {question}\n\nEvidence:\n{evidence}"
    out = _chat(system, user, model, max_tokens=900)
    cited = {int(n) for n in re.findall(r"\[(\d+)\]", out)}
    invalid = sorted(n for n in cited if n < 1 or n > len(hits))
    return out, invalid
