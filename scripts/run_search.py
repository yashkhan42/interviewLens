#!/usr/bin/env python3
"""Citation-first search over the interview corpus from the command line.

    python scripts/run_search.py "where did users get frustrated with onboarding?"
    python scripts/run_search.py "what do people love?" --k 3 --all

--all disables the participant-voice filter. With OPENAI_API_KEY set,
--synthesize adds a theme summary.
"""
import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from interviewlens.env import load_dotenv  # noqa: E402
load_dotenv()

from interviewlens.chunking import speaker_aware_chunks  # noqa: E402
from interviewlens.embedders import build_embedder  # noqa: E402
from interviewlens.index import VectorIndex  # noqa: E402
from interviewlens.ingest import load_interviews  # noqa: E402
from interviewlens.search import run_search  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("query", nargs="+")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--all", action="store_true", help="disable participant-only filter")
    ap.add_argument("--synthesize", action="store_true")
    args = ap.parse_args()
    question = " ".join(args.query)

    interviews = load_interviews(os.path.join(ROOT, "data", "interviews"))
    chunks = speaker_aware_chunks(interviews)
    embedder = build_embedder()
    index = VectorIndex().build(chunks, embedder)

    llm = None
    if os.environ.get("OPENAI_API_KEY"):
        from interviewlens import llm as _llm
        llm = _llm

    hits, spec = run_search(
        question, index, embedder, k=args.k,
        participant_only=(False if args.all else None), llm=llm,
    )

    print(f'\nQ: {question}')
    print(f'   intent={spec.get("intent")}  participant_only={spec.get("participant_only_applied")}\n')
    for i, h in enumerate(hits, 1):
        print(f"[{i}] score={h.score:.3f}  {h.citation()}")
        print(f'    "{h.chunk.text}"')
        if h.question:
            print(f'    (asked: {h.question})')
        print()

    if args.synthesize and llm is not None:
        summary, invalid = llm.synthesize_themes(question, hits)
        print("--- THEME SYNTHESIS ---\n")
        print(summary)
        if invalid:
            print(f"\n[!] synthesis cited evidence not provided: {invalid}")


if __name__ == "__main__":
    main()
