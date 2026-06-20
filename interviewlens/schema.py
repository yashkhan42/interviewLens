"""Core data types passed between pipeline stages."""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class Turn:
    """A single speaker turn in a transcript."""
    interview_id: str
    turn_index: int
    speaker: str          # display name, e.g. "Maya" or "Researcher"
    role: str             # "participant" | "moderator"
    t_start: str          # timestamp string, e.g. "00:14:32"
    text: str


@dataclass
class Interview:
    interview_id: str
    title: str
    participant: str
    turns: List[Turn]


@dataclass
class Chunk:
    """A retrievable unit. For speaker-aware chunking this is one participant
    turn; for naive chunking it is a fixed-size window that may span turns and
    speakers (which is exactly why naive chunking loses attribution)."""
    chunk_id: str
    interview_id: str
    turn_indices: List[int]   # every turn this chunk draws from
    speaker: str              # "mixed" for naive chunks
    role: str                 # "participant" | "moderator" | "mixed"
    t_start: str
    text: str                 # the text we actually embed
    meta: Dict[str, Any] = field(default_factory=dict)


@dataclass
class SearchHit:
    chunk: Chunk
    score: float

    def citation(self) -> str:
        """interview · speaker · timestamp."""
        return f"{self.chunk.interview_id} · {self.chunk.speaker} · {self.chunk.t_start}"

    @property
    def question(self) -> Optional[str]:
        """The moderator question this answer responded to, if captured."""
        return self.chunk.meta.get("question")
