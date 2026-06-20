"""Load transcripts from disk into Interview objects.

The on-disk format is deliberately simple so you can drop *real* Great Question
exports in here without touching code: a JSON file per interview with a list of
turns, each carrying speaker, role, timestamp, text.
"""
from __future__ import annotations
import glob
import json
import os
from typing import List

from .schema import Interview, Turn


def load_interview(path: str) -> Interview:
    with open(path, "r", encoding="utf-8") as f:
        d = json.load(f)
    turns = [
        Turn(
            interview_id=d["interview_id"],
            turn_index=t["turn_index"],
            speaker=t["speaker"],
            role=t["role"],
            t_start=t.get("t_start", ""),
            text=t["text"].strip(),
        )
        for t in d["turns"]
    ]
    turns.sort(key=lambda t: t.turn_index)
    return Interview(
        interview_id=d["interview_id"],
        title=d.get("title", d["interview_id"]),
        participant=d.get("participant", ""),
        turns=turns,
    )


def load_interviews(folder: str) -> List[Interview]:
    paths = sorted(glob.glob(os.path.join(folder, "*.json")))
    if not paths:
        raise FileNotFoundError(f"No interview JSON files found in {folder}")
    return [load_interview(p) for p in paths]
