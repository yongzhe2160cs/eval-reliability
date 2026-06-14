"""McNemar's test for binary single-shot paired comparisons."""

import math

import pytest

from deltagate import is_binary, mcnemar_from_scores, mcnemar_test


def test_exact_matches_binomial_sign_test():
    # 3 vs 0 discordant: exact two-sided p = 2 * P(X <= 0 | Binom(3, 0.5)) = 2 * 1/8.
    r = mcnemar_test(3, 0)
    assert r.method == "mcnemar_exact"
    assert r.statistic is None
    assert r.p_value == pytest.approx(2 * (0.5**3))
    assert r.n_discordant == 3


def test_symmetric_discordant_is_not_significant():
    r = mcnemar_test(10, 10, exact=True)
    assert r.p_value == pytest.approx(1.0)


def test_no_discordant_pairs_is_p_one():
    r = mcnemar_test(0, 0)
    assert r.p_value == 1.0
    assert r.n_discordant == 0


def test_chi2_with_continuity_correction():
    # Large discordant counts use the chi-square approximation by default.
    r = mcnemar_test(40, 10)
    assert r.method == "mcnemar_chi2_cc"
    # statistic = (|40-10|-1)^2 / 50 = 29^2/50 = 16.82
    assert r.statistic == pytest.approx((29.0**2) / 50.0)
    assert r.p_value == pytest.approx(math.erfc(math.sqrt(r.statistic / 2.0)))
    assert r.p_value < 0.05


def test_from_scores_counts_discordants_and_validates_binary():
    a = [1, 1, 1, 0, 1, 0]
    b = [0, 0, 1, 0, 1, 1]
    # A-only: idx 0,1 -> 2 ; B-only: idx 5 -> 1
    r = mcnemar_from_scores(a, b)
    assert (r.n_a_only, r.n_b_only) == (2, 1)

    assert is_binary([0, 1, 1, 0])
    assert not is_binary([0.5, 1.0])
    with pytest.raises(ValueError):  # epoch-averaged / non-binary -> use paired_delta
        mcnemar_from_scores([0.5, 1.0, 0.0], [0.0, 1.0, 1.0])
    with pytest.raises(ValueError):
        mcnemar_from_scores([1, 0, 1], [1, 0])


def test_exact_auto_threshold():
    # <= 25 discordant -> exact; > 25 -> chi-square.
    assert mcnemar_test(12, 10).method == "mcnemar_exact"
    assert mcnemar_test(20, 10).method.startswith("mcnemar_chi2")
    assert mcnemar_test(20, 10, exact=True).method == "mcnemar_exact"
