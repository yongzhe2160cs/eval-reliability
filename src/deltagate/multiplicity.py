"""Multiple-comparison corrections across a suite of eval tasks.

Comparing two models across N tasks multiplies false positives: at alpha=0.05,
scanning 20 tasks yields one "significant win" by luck alone in expectation.
These corrections control the family-wise error rate (Holm-Bonferroni) and the
false discovery rate (Benjamini-Hochberg).

Ported from the eval-reliability toolkit the author contributed to Inspect AI;
the procedures are validated against hand-computed reference p-sets.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

__all__ = ["MultipleComparison", "holm_bonferroni", "benjamini_hochberg"]


@dataclass(frozen=True)
class MultipleComparison:
    """Result of a multiple-comparison correction over a family of tests.

    All lists preserve the order of the input p-values.

    Attributes:
        pvalues: The original (unadjusted) p-values.
        adjusted: Adjusted p-values (Holm-adjusted, or BH q-values), each in
            [0, 1] and directly comparable against ``alpha``.
        rejected: Whether each null hypothesis is rejected at ``alpha``.
        method: ``"holm-bonferroni"`` or ``"benjamini-hochberg"``.
        alpha: The error-rate level the correction controls.
    """

    pvalues: list[float]
    adjusted: list[float]
    rejected: list[bool]
    method: str
    alpha: float

    @property
    def num_rejected(self) -> int:
        """Number of hypotheses rejected (discoveries)."""
        return sum(self.rejected)


def _check(pvalues: Sequence[float], alpha: float) -> None:
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must be in the open interval (0, 1), got {alpha}")
    if any(not (0.0 <= p <= 1.0) for p in pvalues):
        raise ValueError("p-values must all be in [0, 1]")


def holm_bonferroni(pvalues: Sequence[float], alpha: float = 0.05) -> MultipleComparison:
    """Holm-Bonferroni step-down correction (controls family-wise error rate).

    Sorts the ``m`` p-values ascending and compares the k-th smallest against
    ``alpha / (m - k + 1)``, rejecting until the first failure (step-down).
    Adjusted p-values are the running maximum of ``(m - k + 1) * p_(k)``
    (clamped to 1), so they are monotone and directly comparable to ``alpha``.
    Uniformly more powerful than plain Bonferroni at the same FWER.
    """
    _check(pvalues, alpha)
    m = len(pvalues)
    if m == 0:
        return MultipleComparison([], [], [], "holm-bonferroni", alpha)

    order = sorted(range(m), key=lambda i: pvalues[i])
    adjusted_sorted: list[float] = []
    running = 0.0
    for rank, idx in enumerate(order):  # rank = 0..m-1
        adj = min((m - rank) * pvalues[idx], 1.0)
        running = max(running, adj)  # enforce monotonicity
        adjusted_sorted.append(running)

    adjusted = [0.0] * m
    rejected = [False] * m
    for rank, idx in enumerate(order):
        adjusted[idx] = adjusted_sorted[rank]
        rejected[idx] = adjusted_sorted[rank] <= alpha
    return MultipleComparison(list(pvalues), adjusted, rejected, "holm-bonferroni", alpha)


def benjamini_hochberg(pvalues: Sequence[float], alpha: float = 0.05) -> MultipleComparison:
    """Benjamini-Hochberg step-up correction (controls false discovery rate).

    Sorts the ``m`` p-values ascending and finds the largest k with
    ``p_(k) <= (k / m) * alpha``, rejecting all hypotheses up to that rank.
    Adjusted values are BH q-values — the running minimum (from the largest
    p-value down) of ``(m / k) * p_(k)``, clamped to 1 and monotone. FDR
    control is less conservative than family-wise control, so it makes more
    discoveries when many tasks truly differ.
    """
    _check(pvalues, alpha)
    m = len(pvalues)
    if m == 0:
        return MultipleComparison([], [], [], "benjamini-hochberg", alpha)

    order = sorted(range(m), key=lambda i: pvalues[i])
    qvalues_sorted = [0.0] * m
    running = 1.0
    for rank in range(m, 0, -1):  # rank = m..1 (1-based)
        idx = order[rank - 1]
        q = min((m / rank) * pvalues[idx], 1.0)
        running = min(running, q)
        qvalues_sorted[rank - 1] = running

    adjusted = [0.0] * m
    rejected = [False] * m
    for rank, idx in enumerate(order):
        adjusted[idx] = qvalues_sorted[rank]
        rejected[idx] = qvalues_sorted[rank] <= alpha
    return MultipleComparison(list(pvalues), adjusted, rejected, "benjamini-hochberg", alpha)
