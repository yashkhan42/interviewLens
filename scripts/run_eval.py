#!/usr/bin/env python3
"""Run the retrieval eval and print a comparison table.

    python scripts/run_eval.py

Uses sentence-transformers embeddings (downloads a small model on first run).
"""
import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from interviewlens.eval import EvalConfig, evaluate  # noqa: E402
from interviewlens.ingest import load_interviews  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("-k", type=int, default=5)
    args = ap.parse_args()

    interviews = load_interviews(os.path.join(ROOT, "data", "interviews"))
    with open(os.path.join(ROOT, "data", "gold", "eval_queries.json")) as f:
        gold = json.load(f)

    configs = [
        EvalConfig("A  naive chunking (no role filter)",
                   chunker="naive", allow_role_filter=False),
        EvalConfig("B  speaker-aware + participant filter",
                   chunker="speaker_aware", allow_role_filter=True),
    ]

    n_turns = sum(len(iv.turns) for iv in interviews)
    print(f"\nCorpus: {len(interviews)} interviews · {n_turns} turns · {len(gold)} eval queries\n")

    metric_keys = [f"recall@{args.k}", "mrr", f"precision@{args.k}"]
    results = [(c.name, evaluate(c, interviews, gold, k=args.k)) for c in configs]

    label_w = max(len(name) for name, _ in results)
    header = f"{'config'.ljust(label_w)} | " + " | ".join(m.rjust(12) for m in metric_keys)
    print(header)
    print("-" * len(header))
    for name, m in results:
        row = f"{name.ljust(label_w)} | " + " | ".join(f"{m[k]:.3f}".rjust(12) for k in metric_keys)
        print(row)
    print()


if __name__ == "__main__":
    main()
