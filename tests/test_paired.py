"""Paired delta: ported from the author's Inspect AI contribution (hand-verified)."""

from statistics import NormalDist

import numpy as np
import pytest

from deltagate import align_paired, paired_delta

_Z_95 = 1.959963984540054


def test_paired_delta_matches_hand_computation():
    # a - b = [1, 1, 1, 0]: mean 0.75, sample sd 0.5, se 0.25.
    result = paired_delta([1, 1, 1, 0], [0, 0, 0, 0])
    assert result["delta"] == pytest.approx(0.75)
    assert result["stderr"] == pytest.approx(0.25)
    assert result["n"] == 4.0
    assert result["lower"] == pytest.approx(0.75 - _Z_95 * 0.25)
    assert result["upper"] == pytest.approx(0.75 + _Z_95 * 0.25)
    # z = 3.0 -> two-sided p = 2 * Phi(-3).
    assert result["p_value"] == pytest.approx(2 * NormalDist().cdf(-3.0))


def test_paired_se_beats_independent_se_for_correlated_scores():
    # b = a - 0.1 exactly: differences are constant, paired SE collapses to ~0,
    # while the independent-samples SE is sqrt(se_a^2 + se_b^2) > 0. THE point.
    a = [0.9, 0.8, 0.7, 0.6, 0.5]
    b = [0.8, 0.7, 0.6, 0.5, 0.4]
    paired = paired_delta(a, b)
    assert paired["delta"] == pytest.approx(0.1)
    assert paired["stderr"] == pytest.approx(0.0, abs=1e-9)
    se = lambda x: np.std(x, ddof=1) / np.sqrt(len(x))  # noqa: E731
    independent_se = float(np.sqrt(se(a) ** 2 + se(b) ** 2))
    assert independent_se == pytest.approx(0.1)
    assert paired["stderr"] < independent_se


def test_one_sided_alternatives():
    a, b = [1, 1, 1, 0], [0, 0, 0, 0]
    two = paired_delta(a, b, alternative="two-sided")["p_value"]
    greater = paired_delta(a, b, alternative="greater")["p_value"]
    less = paired_delta(a, b, alternative="less")["p_value"]
    assert greater == pytest.approx(two / 2)
    assert less == pytest.approx(1.0 - greater)
    with pytest.raises(ValueError):
        paired_delta(a, b, alternative="sideways")


def test_validation_and_small_samples():
    with pytest.raises(ValueError):
        paired_delta([1, 2, 3], [1, 2])
    with pytest.raises(ValueError):
        paired_delta([1, 2], [1, 2], level=1.0)
    point = paired_delta([1.0], [0.0])
    assert point["lower"] == point["upper"] == point["delta"] == 1.0
    assert point["p_value"] == 1.0


def test_constant_nonzero_diff_degenerate():
    # 0.5 is exactly representable, so the differences are exactly constant.
    r = paired_delta([1.0, 2.0, 3.0], [0.5, 1.5, 2.5])
    assert r["stderr"] == 0.0
    assert r["p_value"] == 0.0  # constant nonzero shift: zero observed noise


def test_align_paired_orders_by_id_and_validates():
    a = {"s2": 1.0, "s1": 0.0}
    b = {"s1": 0.5, "s2": 0.75}
    va, vb = align_paired(a, b)
    assert va == [0.0, 1.0]  # ordered s1, s2
    assert vb == [0.5, 0.75]
    with pytest.raises(ValueError):
        align_paired({"s1": 1.0}, {"s2": 1.0})
