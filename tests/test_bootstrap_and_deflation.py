"""Bootstrap (percentile + BCa) and probabilistic/deflated delta."""

import numpy as np
import pytest

from deltagate import (
    bootstrap_ci,
    bootstrap_delta_ci,
    deflated_delta,
    expected_max_std_delta,
    paired_delta,
    percentile_stat,
    probabilistic_delta,
    standardized_delta,
)
from deltagate._normal import norm_ppf


def test_norm_ppf_known_quantiles():
    assert norm_ppf(0.975) == pytest.approx(1.959964, abs=1e-5)
    assert norm_ppf(0.995) == pytest.approx(2.575829, abs=1e-5)
    assert norm_ppf(0.5) == pytest.approx(0.0, abs=1e-12)


def test_bootstrap_mean_ci_brackets_truth_and_matches_normal():
    rng = np.random.default_rng(2)
    x = rng.normal(0.6, 0.2, 1000)
    ci = bootstrap_ci(x, n_boot=4000, seed=3)
    assert ci["lower"] < 0.6 < ci["upper"]
    # For a large symmetric sample, BCa ~ the normal-approx interval.
    se = float(np.std(x, ddof=1) / np.sqrt(len(x)))
    assert ci["lower"] == pytest.approx(float(np.mean(x)) - 1.96 * se, abs=2.5 * se / 10)
    assert ci["upper"] == pytest.approx(float(np.mean(x)) + 1.96 * se, abs=2.5 * se / 10)


def test_bca_percentile_statistic_brackets_true_tail():
    rng = np.random.default_rng(4)
    x = rng.normal(0.0, 1.0, 1500)
    true_p95 = float(np.percentile(x, 95))
    ci = bootstrap_ci(x, statistic=percentile_stat(95), n_boot=2000, seed=5)
    assert ci["lower"] < true_p95 < ci["upper"]
    assert ci["estimate"] == pytest.approx(true_p95)


def test_bca_shifts_interval_for_skewed_data():
    # Strongly right-skewed data: the BCa interval for the mean should sit to
    # the right of the plain percentile interval (correcting the bias).
    rng = np.random.default_rng(6)
    x = rng.lognormal(0.0, 1.2, 120)
    perc = bootstrap_ci(x, method="percentile", n_boot=4000, seed=7)
    bca = bootstrap_ci(x, method="bca", n_boot=4000, seed=7)
    assert bca["upper"] > perc["upper"]


def test_bootstrap_works_on_binary_scores():
    rng = np.random.default_rng(8)
    x = (rng.random(400) < 0.7).astype(float)
    ci = bootstrap_ci(x, n_boot=2000, seed=9)
    assert ci["lower"] < 0.7 < ci["upper"]
    assert 0 <= ci["lower"] <= ci["upper"] <= 1


def test_bootstrap_degenerate_and_validation():
    point = bootstrap_ci([1.0, 1.0, 1.0], n_boot=200)
    assert point["lower"] == point["upper"] == 1.0
    with pytest.raises(ValueError):
        bootstrap_ci([1.0, 2.0], level=1.5)
    with pytest.raises(ValueError):
        bootstrap_ci([1.0, 2.0], method="magic")
    with pytest.raises(ValueError):
        percentile_stat(150)
    with pytest.raises(ValueError):
        bootstrap_delta_ci([1, 2, 3], [1, 2])


def test_bootstrap_delta_ci_consistent_with_paired_delta():
    rng = np.random.default_rng(10)
    a = rng.normal(0.62, 0.2, 600)
    b = a - rng.normal(0.03, 0.06, 600)
    boot = bootstrap_delta_ci(a, b, n_boot=3000, seed=11)
    pd_ = paired_delta(a, b)
    assert boot["estimate"] == pytest.approx(pd_["delta"])
    assert boot["lower"] == pytest.approx(pd_["lower"], abs=0.002)
    assert boot["upper"] == pytest.approx(pd_["upper"], abs=0.002)


# --- deflation ---------------------------------------------------------------


def test_standardized_delta_hand_value():
    # diffs [1,1,1,0]: mean .75, sd .5 -> standardized delta 1.5.
    assert standardized_delta([1, 1, 1, 0], [0, 0, 0, 0]) == pytest.approx(1.5)


def test_probabilistic_delta_extremes():
    rng = np.random.default_rng(12)
    base = rng.normal(0.6, 0.2, 500)
    strong = probabilistic_delta(base + 0.1 + rng.normal(0, 0.02, 500), base)
    assert strong > 0.999
    null = probabilistic_delta(base + rng.normal(0, 0.05, 500), base)
    assert 0.05 < null < 0.95  # no real effect: nowhere near certainty


def test_expected_max_grows_with_trials():
    assert expected_max_std_delta(1, 0.01) == 0.0
    e5 = expected_max_std_delta(5, 0.01)
    e50 = expected_max_std_delta(50, 0.01)
    assert 0 < e5 < e50


def test_deflated_delta_penalizes_selection():
    rng = np.random.default_rng(13)
    base = rng.normal(0.6, 0.2, 800)
    a = base + 0.015 + rng.normal(0, 0.15, 800)  # marginal real-ish delta
    psr = probabilistic_delta(a, base)
    dsr = deflated_delta(a, base, n_trials=25, var_trial_deltas=0.005)
    assert dsr < psr  # selection correction can only deflate
    assert deflated_delta(a, base, n_trials=1) == pytest.approx(psr)
    # Without the trial variance the correction is impossible -> NaN, not a guess.
    assert np.isnan(deflated_delta(a, base, n_trials=25))
    # Supplying the trial deltas themselves works too.
    trials = rng.normal(0.0, np.sqrt(0.005), 25)
    assert 0 <= deflated_delta(a, base, n_trials=25, trial_deltas=trials) <= 1
