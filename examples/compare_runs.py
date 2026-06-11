#!/usr/bin/env python3
"""Compare two eval runs from files — the reusable entry point.

Point it at two per-sample score files for the *same* task (model A and
model B on the same samples) and get the full deltagate verdict: paired CI,
BCa bootstrap CI, P(real), minimum detectable delta, and red flags.

Usage:

    # On the committed sample data (a realistic lm-eval --log_samples pair):
    python examples/compare_runs.py

    # On your own lm-evaluation-harness --log_samples files:
    python examples/compare_runs.py samples_gsm8k_A.jsonl samples_gsm8k_B.jsonl --metric acc

    # On Inspect AI logs, or plain CSV/JSON (id,score):
    python examples/compare_runs.py a.eval b.eval --format inspect --scorer match
    python examples/compare_runs.py a.csv b.csv --format raw

    # If this comparison is the best of several variants you tried:
    python examples/compare_runs.py A.jsonl B.jsonl --n-trials 25
"""

from __future__ import annotations

import argparse
from pathlib import Path

from deltagate.adapters import (
    InspectLogAdapter,
    LMEvalHarnessAdapter,
    RawScoresAdapter,
    compare_runs,
)

SAMPLE_DATA = Path(__file__).parent / "sample_data"


def build_adapter(args: argparse.Namespace):
    if args.format == "lm-eval":
        return LMEvalHarnessAdapter(metric=args.metric)
    if args.format == "inspect":
        return InspectLogAdapter(scorer=args.scorer)
    if args.format == "raw":
        return RawScoresAdapter()
    raise ValueError(f"unknown format {args.format!r}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Paired statistical comparison of two eval runs on the same samples."
    )
    parser.add_argument(
        "file_a",
        nargs="?",
        default=SAMPLE_DATA / "samples_gsm8k_modelA.jsonl",
        help="per-sample scores for model A (default: bundled sample data)",
    )
    parser.add_argument(
        "file_b",
        nargs="?",
        default=SAMPLE_DATA / "samples_gsm8k_modelB.jsonl",
        help="per-sample scores for model B",
    )
    parser.add_argument(
        "--format",
        choices=["lm-eval", "inspect", "raw"],
        default="lm-eval",
        help="input format (default: lm-eval --log_samples JSONL)",
    )
    parser.add_argument(
        "--metric", default="acc", help="per-sample metric key for lm-eval files (default: acc)"
    )
    parser.add_argument(
        "--scorer", default=None, help="scorer name for Inspect logs (default: first scorer)"
    )
    parser.add_argument(
        "--n-trials",
        type=int,
        default=1,
        help="how many variants were tried before reporting this one",
    )
    parser.add_argument(
        "--trial-deltas",
        type=str,
        default=None,
        help="comma-separated standardized deltas of the other trials "
        "(required for the best-of-N correction to be computable)",
    )
    parser.add_argument("--alpha", type=float, default=0.05)
    args = parser.parse_args()

    name = f"{Path(args.file_a).stem} vs {Path(args.file_b).stem}"
    trial_deltas = [float(x) for x in args.trial_deltas.split(",")] if args.trial_deltas else None
    report = compare_runs(
        build_adapter(args),
        args.file_a,
        args.file_b,
        name=name,
        alpha=args.alpha,
        n_trials=args.n_trials,
        trial_deltas=trial_deltas,
    )
    print(report.render())
    if args.n_trials == 1:
        print("\n(If this run was selected from several prompt/config variants, re-run")
        print(" with --n-trials N — selection bias inflates naive significance.)")


if __name__ == "__main__":
    main()
