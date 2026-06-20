"""Two chunking strategies, so the eval can compare them.

* naive_chunks         - fixed-size word windows, ignores speakers. Splits
  questions from answers and can't be attributed to one speaker/timestamp.
* speaker_aware_chunks - one chunk per participant turn; the moderator's
  question is kept in metadata. Each chunk has a single speaker + timestamp.
"""
from __future__ import annotations
from typing import List

from .schema import Chunk, Interview


def _ts_for_turn(iv: Interview, turn_index: int) -> str:
    for t in iv.turns:
        if t.turn_index == turn_index:
            return t.t_start
    return ""


def naive_chunks(
    interviews: List[Interview],
    window_words: int = 120,
    overlap_words: int = 40,
) -> List[Chunk]:
    """Fixed-size sliding window over the concatenated transcript text.

    Windows respect interview boundaries (even a naive splitter shouldn't merge
    two different people's interviews) but ignore speaker boundaries within an
    interview - which is the failure we want to demonstrate.
    """
    if overlap_words >= window_words:
        raise ValueError("overlap must be smaller than window")
    step = window_words - overlap_words
    chunks: List[Chunk] = []
    cid = 0
    for iv in interviews:
        # word stream tagged with the turn each word came from
        stream = [(w, t.turn_index) for t in iv.turns for w in t.text.split()]
        i = 0
        while i < len(stream):
            window = stream[i : i + window_words]
            if not window:
                break
            text = " ".join(w for w, _ in window)
            turn_indices = sorted({ti for _, ti in window})
            first_turn = window[0][1]
            chunks.append(
                Chunk(
                    chunk_id=f"naive-{cid}",
                    interview_id=iv.interview_id,
                    turn_indices=turn_indices,
                    speaker="mixed",
                    role="mixed",
                    t_start=_ts_for_turn(iv, first_turn),
                    text=text,
                    meta={"chunker": "naive"},
                )
            )
            cid += 1
            if i + window_words >= len(stream):
                break
            i += step
    return chunks


def speaker_aware_chunks(interviews: List[Interview]) -> List[Chunk]:
    """One chunk per participant turn, with its prompting question in metadata."""
    chunks: List[Chunk] = []
    cid = 0
    for iv in interviews:
        turns = iv.turns
        for pos, t in enumerate(turns):
            if t.role != "participant":
                continue
            # the immediately preceding moderator turn = the question asked
            prev = turns[pos - 1] if pos > 0 else None
            question = prev.text if (prev and prev.role == "moderator") else None
            # embed the answer; keep the question as context so the hit stays
            # attributable to a single turn
            chunks.append(
                Chunk(
                    chunk_id=f"sa-{cid}",
                    interview_id=iv.interview_id,
                    turn_indices=[t.turn_index],
                    speaker=t.speaker,
                    role="participant",
                    t_start=t.t_start,
                    text=t.text,  # embed the answer only; question is context
                    meta={
                        "chunker": "speaker_aware",
                        "question": question,
                        "participant": iv.participant,
                        "primary_turn": t.turn_index,
                    },
                )
            )
            cid += 1
    return chunks


CHUNKERS = {
    "naive": naive_chunks,
    "speaker_aware": speaker_aware_chunks,
}
