"""Power helpers (textbook-verified) + variance/red-flag diagnostics."""

import numpy as np
import pytest

from deltagate import (
    min_samples_for_delta,
    minimum_detectable_delta,
    power_for_samples,
    red_flags,
    variance_components,
)


def test_min_samples_textbook_values():
    # Classic: d/sd = 0.5, alpha .05 two-sided, power .8 -> n = 32.
    assert min_samples_for_delta(0.5, 1.0, power=0.8, alpha=0.05) == 32
    # Halving the effect ~quadruples n.
    assert min_samples_for_delta(0.25, 1.0) == 126


def test_power_inverts_min_samples():
    n = min_samples_for_delta(0.5, 1.0, power=0.8)
    assert power_for_samples(n, 0.5, 1.0) >= 0.8
    assert power_for_samples(n - 1, 0.5, 1.0) < 0.8


def test_power_validation():
    with pytest.raises(ValueError):
        min_samples_for_delta(0.0, 1.0)
    with pytest.raises(ValueError):
        min_samples_for_delta(0.5, 0.0)
    with pytest.raises(ValueError):
        power_for_samples(0, 0.5, 1.0)


def test_minimum_detectable_delta_consistent_with_power():
    mdd = minimum_detectable_delta(200, sd_diff=0.4)
    # At the MDD, power is (essentially exactly) the 80% target.
    assert power_for_samples(200, mdd, 0.4) == pytest.approx(0.8, abs=1e-6)
    # Just below it, power falls short.
    assert power_for_samples(200, 0.9 * mdd, 0.4) < 0.8


def test_variance_components_match_numpy():
    rng = np.random.default_rng(0)
    x = rng.normal(0.6, 0.2, 500)
    vc = variance_components(x)
    assert vc["variance"] == pytest.approx(float(np.var(x, ddof=1)))
    assert vc["stderr"] == pytest.approx(float(np.std(x, ddof=1) / np.sqrt(500)))
    assert vc["n"] == 500.0


def test_design_effect_exceeds_one_under_clustering():
    # Perfectly correlated within clusters: clustering inflates the SE.
    scores = [1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0]
    clusters = ["a", "a", "b", "b", "c", "c", "d", "d"]
    vc = variance_components(scores, clusters=clusters)
    assert vc["design_effect"] > 1.0
    with pytest.raises(ValueError):
        variance_components(scores, clusters=["a"])


def test_red_flags_each_pattern():
    rng = np.random.default_rng(1)
    healthy_a = rng.normal(0.6, 0.2, 200)
    healthy_b = rng.normal(0.55, 0.2, 200)
    assert red_flags(healthy_a, healthy_b) == []

    same = list(rng.random(50))
    assert [f.name for f in red_flags(same, same)] == ["identical_runs"]

    # Quarter-multiples make the constant shift exactly representable.
    a = rng.integers(1, 8, 50) * 0.25
    names = [f.name for f in red_flags(a, a - 0.25)]
    assert "constant_shift" in names

    hot = rng.choice([1.0, 1.0, 1.0, 1.0, 0.99], 100)
    cold = rng.normal(0.5, 0.2, 100)
    assert "ceiling" in [f.name for f in red_flags(hot, cold)]
    assert "floor" in [f.name for f in red_flags(cold, np.abs(rng.normal(0.0, 0.005, 100)))]

    base = rng.normal(0.5, 0.3, 400)
    nearly_same = base - 0.02 + rng.normal(0, 0.001, 400)
    assert "near_zero_noise" in [f.name for f in red_flags(base, nearly_same)]
