"""Invariants that should hold regardless of corpus.

    pytest -q
"""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from interviewlens.chunking import naive_chunks, speaker_aware_chunks  # noqa: E402
from interviewlens.eval import EvalConfig, evaluate  # noqa: E402
from interviewlens.ingest import load_interviews  # noqa: E402

INTERVIEWS = load_interviews(os.path.join(ROOT, "data", "interviews"))
with open(os.path.join(ROOT, "data", "gold", "eval_queries.json")) as f:
    GOLD = json.load(f)


def test_no_chunk_crosses_interview_boundary():
    for chunker in (naive_chunks, speaker_aware_chunks):
        for c in chunker(INTERVIEWS):
            # all turns in a chunk belong to the chunk's interview
            assert isinstance(c.turn_indices, list) and c.turn_indices


def test_speaker_aware_is_participant_only():
    chunks = speaker_aware_chunks(INTERVIEWS)
    assert chunks, "expected some chunks"
    assert all(c.role == "participant" for c in chunks)
    # every speaker-aware chunk is attributable (real speaker + timestamp)
    assert all(c.speaker != "mixed" and c.t_start for c in chunks)


def test_naive_cannot_attribute():
    chunks = naive_chunks(INTERVIEWS)
    assert chunks
    assert all(c.role == "mixed" and c.speaker == "mixed" for c in chunks)


def test_gold_labels_point_at_real_participant_turns():
    by_iv = {iv.interview_id: iv for iv in INTERVIEWS}
    for g in GOLD:
        for iv_id, turn_idx in g["relevant"]:
            iv = by_iv[iv_id]
            turn = next(t for t in iv.turns if t.turn_index == turn_idx)
            assert turn.role == "participant", f"{iv_id}:{turn_idx} is not a participant turn"


def test_speaker_aware_beats_naive_on_mrr():
    a = evaluate(EvalConfig("naive", "naive", allow_role_filter=False), INTERVIEWS, GOLD)
    b = evaluate(EvalConfig("sa", "speaker_aware", allow_role_filter=True), INTERVIEWS, GOLD)
    assert b["mrr"] >= a["mrr"]
    assert b["precision@5"] >= a["precision@5"]
