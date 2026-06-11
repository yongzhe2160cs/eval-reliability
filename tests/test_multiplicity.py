"""Holm / BH: ported reference p-sets, hand-verified in the Inspect contribution."""

import pytest

from deltagate import benjamini_hochberg, holm_bonferroni


def test_holm_known_pset():
    # p = [.01..05]: Holm rejects only the smallest; adjusted = running max of
    # (m - k + 1) * p_(k) = [0.05, 0.08, 0.09, 0.09, 0.09].
    r = holm_bonferroni([0.01, 0.02, 0.03, 0.04, 0.05], alpha=0.05)
    assert r.adjusted == pytest.approx([0.05, 0.08, 0.09, 0.09, 0.09])
    assert r.rejected == [True, False, False, False, False]
    assert r.num_rejected == 1


def test_holm_preserves_input_order():
    r = holm_bonferroni([0.04, 0.01, 0.05, 0.02, 0.03], alpha=0.05)
    assert r.rejected == [False, True, False, False, False]
    assert r.adjusted[1] == pytest.approx(0.05)


def test_bh_known_psets():
    # p = [.01..05]: BH rejects all five; q-values all 0.05.
    r = benjamini_hochberg([0.01, 0.02, 0.03, 0.04, 0.05], alpha=0.05)
    assert r.adjusted == pytest.approx([0.05] * 5)
    assert r.rejected == [True] * 5
    # Step-up with a gap: only the smallest survives.
    r2 = benjamini_hochberg([0.005, 0.04, 0.5], alpha=0.05)
    assert r2.adjusted == pytest.approx([0.015, 0.06, 0.5])
    assert r2.rejected == [True, False, False]


def test_bh_at_least_as_many_discoveries_as_holm():
    pvals = [0.001, 0.012, 0.03, 0.04, 0.2, 0.5]
    assert benjamini_hochberg(pvals).num_rejected >= holm_bonferroni(pvals).num_rejected


def test_validation_and_empty():
    with pytest.raises(ValueError):
        holm_bonferroni([0.1, 1.5])
    with pytest.raises(ValueError):
        benjamini_hochberg([0.1], alpha=0.0)
    assert holm_bonferroni([]).num_rejected == 0
    assert benjamini_hochberg([]).adjusted == []
