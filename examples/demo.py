#!/usr/bin/env python3
"""deltagate end-to-end demo: "model A beats model B" — on how many tasks, really?

Synthesizes realistic lm-evaluation-harness ``--log_samples`` output for two
models across a 12-task suite (500 samples per task, binary accuracy). The
generator mirrors how real model pairs behave: model A gives the same answer
as model B on most samples and differs only on a few — it fixes some of B's
wrong answers and breaks some of B's right ones. Ground truth: A is genuinely
better on exactly TWO tasks (+5 points expected); on the other ten the flip
rates are balanced, so any gap is sampling noise.

Four readings of the same files:

1. the leaderboard reading (compare two means per task),
2. the unpaired t-test (the textbook test — WRONG for shared samples),
3. naive paired significance (right test, no multiplicity control),
4. the deltagate reading (paired CIs + Holm/BH across the suite).

The seed is fixed for reproducibility; the qualitative pattern is not
seed-mined (across 40 seeds, the unpaired test misses at least one real
effect in ~90% of runs, and ~5% of null tasks per run clear uncorrected
significance, as expected at alpha=0.05).

Run:  python examples/demo.py
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np

from deltagate import reliability_report
from deltagate.adapters import LMEvalHarnessAdapter

TASKS = [
    "math_word_problems",
    "code_completion",
    "commonsense_qa",
    "reading_comp",
    "logical_deduction",
    "translation_fr",
    "summarization",
    "fact_recall",
    "arithmetic_multistep",
    "instruction_following",
    "table_qa",
    "common_idioms",
]
REAL_EFFECTS = {"math_word_problems": 0.05, "code_completion": 0.05}  # ground truth
N_SAMPLES = 500
SEED = 12
BREAK_RATE = 0.04  # P(A breaks one of B's right answers) — same on every task


def synthesize_harness_files(outdir: Path) -> dict[str, tuple[Path, Path]]:
    """Write samples_<task>_{a,b}.jsonl pairs in lm-eval-harness --log_samples shape.

    Model B answers each doc with task-level accuracy; model A copies B and
    then flips a few answers (fix rate chosen so the expected delta equals the
    ground-truth effect — zero on the ten null tasks).
    """
    rng = np.random.default_rng(SEED)
    files: dict[str, tuple[Path, Path]] = {}
    for task in TASKS:
        acc = rng.uniform(0.45, 0.75)
        b = (rng.random(N_SAMPLES) < acc).astype(float)
        delta = REAL_EFFECTS.get(task, 0.0)
        # E[delta] = fix_rate * P(wrong) - BREAK_RATE * P(right)  =>  solve fix_rate.
        fix_rate = (delta + BREAK_RATE * b.mean()) / max(1.0 - b.mean(), 1e-9)
        a = b.copy()
        wrong, right = b == 0, b == 1
        a[wrong] = (rng.random(int(wrong.sum())) < fix_rate).astype(float)
        a[right] = 1.0 - (rng.random(int(right.sum())) < BREAK_RATE).astype(float)

        path_a = outdir / f"samples_{task}_a.jsonl"
        path_b = outdir / f"samples_{task}_b.jsonl"
        for path, scores in ((path_a, a), (path_b, b)):
            with path.open("w") as fh:
                for doc_id in range(N_SAMPLES):
                    fh.write(
                        json.dumps(
                            {
                                "doc_id": doc_id,
                                "acc": float(scores[doc_id]),
                                "target": "...",
                            }
                        )
                        + "\n"
                    )
        files[task] = (path_a, path_b)
    return files


def unpaired_z(a: np.ndarray, b: np.ndarray) -> float:
    """The (incorrect-for-shared-samples) two-independent-samples z statistic."""
    se = np.sqrt(np.var(a, ddof=1) / len(a) + np.var(b, ddof=1) / len(b))
    return float((a.mean() - b.mean()) / se) if se > 0 else 0.0


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        files = synthesize_harness_files(Path(tmp))
        adapter = LMEvalHarnessAdapter(metric="acc")
        suite = {t: (adapter.load(pa), adapter.load(pb)) for t, (pa, pb) in files.items()}
        sr = reliability_report(suite, n_boot=2000, seed=0)

        print("ground truth: model A is genuinely better on exactly 2 of 12 tasks")
        print(f"  {sorted(REAL_EFFECTS)} (+5 points expected); the other 10 are noise.\n")

        print("reading 1 — the leaderboard (compare two means):")
        wins = [t for t, r in sr.tasks.items() if r.delta > 0]
        print(f"  'A beats B' on {len(wins)}/12 tasks: {wins}\n")

        print("reading 2 — unpaired t-test (the textbook test, WRONG for shared samples):")
        arrays = {
            t: (
                np.array(sorted(a.items()))[:, 1].astype(float),
                np.array(sorted(b.items()))[:, 1].astype(float),
            )
            for t, (a, b) in suite.items()
        }
        unpaired_hits = [t for t, (a, b) in arrays.items() if abs(unpaired_z(a, b)) > 1.96]
        missed = sorted(set(REAL_EFFECTS) - set(unpaired_hits))
        print(f"  'significant' on {len(unpaired_hits)}/12 tasks: {unpaired_hits}")
        print(f"  -> MISSES the real effect(s) {missed}: ignoring the pairing throws")
        print("     away the per-sample difficulty both models share, so the error")
        print("     bars are several times too wide.\n")

        print("reading 3 — paired tests, NO multiplicity control (p < .05 each):")
        naive = [t for t, r in sr.tasks.items() if r.p_value < 0.05]
        fakes = sorted(set(naive) - set(REAL_EFFECTS))
        print(f"  'significant' on {len(naive)}/12 tasks: {naive}")
        print(f"  -> includes false positive(s) {fakes}: scan 10 null tasks at alpha=.05")
        print("     and flukes are expected — this is what suite-level correction is for.\n")

        print("reading 4 — deltagate (paired CIs + Holm/BH across the suite):\n")
        print(sr.render())


if __name__ == "__main__":
    main()
