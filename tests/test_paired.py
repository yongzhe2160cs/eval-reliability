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


def test_clustered_delta_se_inflates_with_within_cluster_correlation():
    # Two clusters of 4 pairs. Within each cluster the per-sample differences are
    # identical (perfect positive within-cluster correlation), so the effective
    # sample size is ~2 clusters, not 8 pairs: the clustered SE must exceed the
    # i.i.d. SE and the design effect must be > 1.
    diffs_by_cluster = {"t1": [0.2, 0.2, 0.2, 0.2], "t2": [-0.1, -0.1, -0.1, -0.1]}
    a, b, clusters = [], [], []
    for label, ds in diffs_by_cluster.items():
        for d in ds:
            a.append(d)
            b.append(0.0)
            clusters.append(label)

    iid = paired_delta(a, b)
    clustered = paired_delta(a, b, clusters=clusters)
    assert clustered["delta"] == pytest.approx(iid["delta"])
    assert clustered["stderr_iid"] == pytest.approx(iid["stderr"])
    assert clustered["stderr"] > clustered["stderr_iid"]
    assert clustered["design_effect"] > 1.0
    # The CI is correspondingly wider when clustering is accounted for.
    assert (clustered["upper"] - clustered["lower"]) > (iid["upper"] - iid["lower"])


def test_clustered_delta_matches_diagnostics_estimator():
    # paired_delta(clusters=...) on the diffs must equal variance_components'
    # clustered estimator applied to those same diffs (consistency across modules).
    from deltagate import variance_components

    rng = np.random.default_rng(11)
    n = 60
    labels = [f"g{i % 6}" for i in range(n)]
    a = list(rng.normal(0, 1, n))
    b = list(rng.normal(0, 1, n))
    diffs = [ai - bi for ai, bi in zip(a, b, strict=True)]
    r = paired_delta(a, b, clusters=labels)
    vc = variance_components(diffs, clusters=labels)
    assert r["stderr"] == pytest.approx(vc["stderr_clustered"])


def test_clustered_requires_one_label_per_pair():
    with pytest.raises(ValueError):
        paired_delta([1.0, 0.0, 1.0], [0.0, 0.0, 0.0], clusters=["a", "b"])


def test_align_paired_orders_by_id_and_validates():
    a = {"s2": 1.0, "s1": 0.0}
    b = {"s1": 0.5, "s2": 0.75}
    va, vb = align_paired(a, b)
    assert va == [0.0, 1.0]  # ordered s1, s2
    assert vb == [0.5, 0.75]
    with pytest.raises(ValueError):
        align_paired({"s1": 1.0}, {"s2": 1.0})
