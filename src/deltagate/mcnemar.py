"""McNemar's test for paired *binary* single-shot comparisons.

For binary (0/1) per-sample scores on shared samples, the normal-approximation
paired delta is not the most natural test: only the **discordant** samples — the
ones where exactly one model is right — carry information about which model is
better, and the exact answer is a binomial sign test on those. McNemar's test is
both more correct in small samples and more legible ("the models disagree on N
items; A wins n_a_only of them") than a z-statistic on a difference of means.

Use :func:`mcnemar_test` directly on the two discordant counts, or
:func:`mcnemar_from_scores` to compute them from two aligned 0/1 vectors. For
non-binary or multi-epoch (aggregated, hence non-0/1) scores, fall back to
:func:`deltagate.paired_delta` / :func:`deltagate.evaluate_comparison`, whose
CLT/normal-approximation delta handles arbitrary per-sample values.

Ported from the author's lm-evaluation-harness contribution; pure stdlib (the
exact test is a closed-form binomial sum, the asymptotic test a chi-square with
one degree of freedom via ``math.erfc``).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

__all__ = ["McNemarResult", "mcnemar_test", "mcnemar_from_scores", "is_binary"]


@dataclass(frozen=True)
class McNemarResult:
    """Outcome of McNemar's test for a pair of binary (0/1) score vectors.

    ``n_a_only`` counts samples A got right and B got wrong; ``n_b_only`` the
    reverse. Concordant samples (both right or both wrong) carry no information
    about the difference and are ignored by the test.
    """

    n_a_only: int
    n_b_only: int
    statistic: float | None
    p_value: float
    method: str

    @property
    def n_discordant(self) -> int:
        return self.n_a_only + self.n_b_only


def _binom_two_sided_p(b: int, c: int) -> float:
    """Exact two-sided McNemar p-value: under H0 the ``b`` discordant successes
    are ``Binomial(b + c, 0.5)``. Summed in closed form with ``math.comb``.
    """
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) * (0.5**n)
    return min(1.0, 2.0 * tail)


def mcnemar_test(
    n_a_only: int,
    n_b_only: int,
    *,
    exact: bool | None = None,
    continuity_correction: bool = True,
) -> McNemarResult:
    """McNemar's test for two paired binary classifiers.

    Args:
        n_a_only: samples A got right and B got wrong (discordant ``b``).
        n_b_only: samples A got wrong and B got right (discordant ``c``).
        exact: use the exact binomial test. Defaults to ``True`` when there are
            at most 25 discordant pairs (where the chi-square approximation is
            unreliable) and ``False`` otherwise.
        continuity_correction: apply Edwards' continuity correction to the
            chi-square statistic. Ignored by the exact test.

    Returns:
        A :class:`McNemarResult` with the discordant counts, the test statistic
        (``None`` for the exact test), the two-sided p-value, and the method.
    """
    b, c = int(n_a_only), int(n_b_only)
    if b < 0 or c < 0:
        raise ValueError("discordant counts must be non-negative")
    n = b + c
    if n == 0:
        return McNemarResult(b, c, 0.0, 1.0, "mcnemar_exact")

    if exact is None:
        exact = n <= 25

    if exact:
        return McNemarResult(b, c, None, _binom_two_sided_p(b, c), "mcnemar_exact")

    delta = abs(b - c)
    if continuity_correction:
        delta = max(0.0, delta - 1.0)
    statistic = (delta * delta) / n
    # Survival function of a chi-square with 1 dof: P(X > x) = erfc(sqrt(x / 2)).
    p_value = math.erfc(math.sqrt(statistic / 2.0))
    method = "mcnemar_chi2_cc" if continuity_correction else "mcnemar_chi2"
    return McNemarResult(b, c, statistic, p_value, method)


def is_binary(values: Sequence[float]) -> bool:
    """True iff every value is exactly 0.0 or 1.0 (the McNemar precondition)."""
    x = np.asarray(values, dtype=float)
    return bool(x.size) and bool(np.all((x == 0.0) | (x == 1.0)))


def mcnemar_from_scores(
    scores_a: Sequence[float],
    scores_b: Sequence[float],
    *,
    exact: bool | None = None,
    continuity_correction: bool = True,
) -> McNemarResult:
    """McNemar's test from two aligned binary (0/1) score vectors.

    The vectors must be aligned by sample (see :func:`deltagate.align_paired`)
    and contain only 0.0/1.0 values — raise otherwise, since McNemar is defined
    only for binary single-shot outcomes. For non-binary or epoch-averaged
    scores use :func:`deltagate.paired_delta` instead.
    """
    a = np.asarray(scores_a, dtype=float)
    b = np.asarray(scores_b, dtype=float)
    if a.shape != b.shape or a.ndim != 1:
        raise ValueError("scores_a and scores_b must be 1-D and the same length")
    if not is_binary(a) or not is_binary(b):
        raise ValueError(
            "McNemar's test requires binary (0/1) scores on both sides; for "
            "non-binary or epoch-averaged scores use paired_delta instead"
        )
    n_a_only = int(np.count_nonzero((a == 1.0) & (b == 0.0)))
    n_b_only = int(np.count_nonzero((a == 0.0) & (b == 1.0)))
    return mcnemar_test(
        n_a_only, n_b_only, exact=exact, continuity_correction=continuity_correction
    )
