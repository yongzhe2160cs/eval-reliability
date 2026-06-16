"""Regression test on a real GPQA Diamond run (vendored fixture).

Fixture: tests/data/gpqa_diamond_scores.csv — a scores-only derivative of an
inspect_evals/gpqa_diamond run, provided by ipfloater (Steph Linds) on Inspect
issue #4206. Apache-2.0; see tests/data/gpqa_diamond_scores.csv.NOTICE.

The load-bearing invariant this locks in: the 5 epochs per item must be
aggregated to ONE per-item mean per model *before* comparing the two models.
On those 198 per-item pairs the paired analysis (which exploits the shared
items) calls the gap significant while the unpaired/independent-samples view of
the same numbers does not:

    paired p < 0.05 < unpaired p

Counting the 5 epochs as independent observations (the bug) inflates n ~5x,
collapses the standard error, and destroys this flip — which is exactly what
the test below pins down.
"""

import csv
import math
from collections import defaultdict
from pathlib import Path
from statistics import NormalDist, mean, variance

import pytest

from deltagate import paired_delta

DATA = Path(__file__).parent / "data" / "gpqa_diamond_scores.csv"
MODEL_A = "openai/gpt-5-nano-2025-08-07"
MODEL_B = "openai/gpt-5.4-mini-2026-03-17"


def _load_per_item_means():
    """Load the CSV and aggregate the 5 epochs to one mean score per item, per
    model. Returns (items, a_means, b_means) aligned by item id."""
    scores: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    with DATA.open(newline="") as fh:
        reader = csv.DictReader(fh)
        assert reader.fieldnames == ["item_id", "model_id", "score", "epoch"]
        for row in reader:
            scores[row["model_id"]][row["item_id"]].append(float(row["score"]))

    items = sorted(scores[MODEL_A])
    # every item must have exactly 5 epochs for both models
    for model in (MODEL_A, MODEL_B):
        assert set(scores[model]) == set(items)
        assert all(len(scores[model][i]) == 5 for i in items)

    a = [mean(scores[MODEL_A][i]) for i in items]
    b = [mean(scores[MODEL_B][i]) for i in items]
    return items, a, b


def _independent_p(a, b):
    """Unpaired two-sample test on the same per-item means, using the repo's own
    idiom (independent SE = sqrt(se_a^2 + se_b^2); z-test on the difference)."""
    se = lambda x: math.sqrt(variance(x) / len(x))  # noqa: E731
    se_ind = math.sqrt(se(a) ** 2 + se(b) ** 2)
    z = (mean(a) - mean(b)) / se_ind
    return 2 * NormalDist().cdf(-abs(z)), se_ind


def test_fixture_shape():
    items, a, b = _load_per_item_means()
    assert len(items) == 198
    assert len(a) == len(b) == 198
    # 198 items x 5 epochs x 2 models
    with DATA.open(newline="") as fh:
        assert sum(1 for _ in csv.reader(fh)) - 1 == 1980


def test_paired_vs_unpaired_significance_flip():
    """THE invariant: on epoch-aggregated per-item means, paired says significant
    (p < 0.05) while unpaired does not (p > 0.05). Identical inputs, opposite
    verdicts — the whole reason the paired analysis matters."""
    _items, a, b = _load_per_item_means()

    paired = paired_delta(a, b)
    unpaired_p, se_ind = _independent_p(a, b)

    # measured ~0.035 (paired) vs ~0.148 (unpaired); pin with tolerance.
    assert paired["p_value"] == pytest.approx(0.035, abs=0.01)
    assert unpaired_p == pytest.approx(0.148, abs=0.02)

    # the load-bearing flip.
    assert paired["p_value"] < 0.05 < unpaired_p

    # sanity: pairing materially shrinks the SE on the SAME delta.
    assert paired["delta"] == pytest.approx(mean(a) - mean(b))
    assert paired["stderr"] < se_ind
    design_effect = (se_ind / paired["stderr"]) ** 2
    # correlated per-item scores (r ~ 0.53) => unpaired variance ~2x paired.
    assert design_effect > 1.8  # measured ~2.12
