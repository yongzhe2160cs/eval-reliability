"""Eval-noise diagnostics: variance components, design effect, red flags.

Before arguing about a delta, know the noise floor of the eval itself. This
module exposes the variance components behind a mean score (ported from the
eval-reliability toolkit the author contributed to Inspect AI, made
framework-agnostic), the minimum delta the eval could even detect at its
sample size, and a set of conservative red-flag heuristics for degenerate
comparisons (duplicated runs, saturated benchmarks, suspiciously uniform
shifts) that frequently masquerade as findings.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from .power import min_samples_for_delta, power_for_samples

__all__ = ["variance_components", "minimum_detectable_delta", "red_flags", "RedFlag"]


def variance_components(
    scores: Sequence[float],
    clusters: Sequence[object] | None = None,
) -> dict[str, float]:
    """Variance components behind a mean score — the eval's noise floor.

    Returns ``n``, sample ``variance``, the i.i.d. CLT ``stderr`` of the mean,
    and — when ``clusters`` labels are given (e.g. question group, document,
    subtask) — the cluster-robust ``stderr_clustered`` plus the
    ``design_effect`` ``(stderr_clustered / stderr)**2``: how much
    within-cluster correlation inflates the variance of the mean (1.0 = no
    clustering effect; 2.0 means you effectively have half the independent
    samples you think you have).

    The clustered standard error follows the standard cluster-robust variance
    estimator with a finite-cluster correction ``C / (C - 1)``.
    """
    x = np.asarray(scores, dtype=float)
    n = len(x)
    out: dict[str, float] = {"n": float(n)}
    out["variance"] = float(np.var(x, ddof=1)) if n > 1 else 0.0
    out["stderr"] = float(np.std(x, ddof=1) / np.sqrt(n)) if n > 1 else 0.0

    if clusters is not None:
        if len(clusters) != n:
            raise ValueError(
                f"clusters must have one label per score (got {len(clusters)} for {n})"
            )
        labels = np.asarray(clusters)
        unique = np.unique(labels)
        c = len(unique)
        if c < 2:
            out["stderr_clustered"] = 0.0
            out["design_effect"] = 0.0
            return out
        mean = float(x.mean())
        clustered_var = 0.0
        for label in unique:
            e = x[labels == label] - mean
            s = float(e.sum())
            clustered_var += s * s  # sum_i sum_j e_i e_j within the cluster
        se_cl = float(np.sqrt(clustered_var * c / (c - 1)) / n)
        out["stderr_clustered"] = se_cl
        out["design_effect"] = (se_cl / out["stderr"]) ** 2 if out["stderr"] > 0 else 0.0
    return out


def minimum_detectable_delta(
    n: int,
    sd_diff: float,
    power: float = 0.8,
    alpha: float = 0.05,
) -> float:
    """Smallest paired delta detectable with ``n`` pairs at the given power/level.

    Inverts the power formula: the delta for which ``n`` pairs give exactly
    ``power``. Report this next to any observed delta — an observed delta far
    below it is unresolvable at this sample size, full stop.
    """
    if n < 1:
        raise ValueError(f"n must be >= 1, got {n}")
    # Binary search on delta using the closed-form power (monotone in delta).
    lo, hi = 1e-12, 10.0 * sd_diff
    while min_samples_for_delta(hi, sd_diff, power=power, alpha=alpha) > n:
        hi *= 2.0
        if hi > 1e9:  # pragma: no cover - absurd inputs
            return float("inf")
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if power_for_samples(n, mid, sd_diff, alpha=alpha) >= power:
            hi = mid
        else:
            lo = mid
    return 0.5 * (lo + hi)


@dataclass(frozen=True)
class RedFlag:
    """A named diagnostic flag with a human-readable explanation."""

    name: str
    message: str


def red_flags(
    scores_a: Sequence[float],
    scores_b: Sequence[float],
    ceiling: float = 0.98,
    floor: float = 0.02,
) -> list[RedFlag]:
    """Conservative heuristics for degenerate or misleading comparisons.

    These are *red flags, not verdicts* — each names a pattern that frequently
    indicates a broken comparison and says why it matters:

    * ``identical_runs`` — the two score vectors are exactly identical. Almost
      always the same run loaded twice (or a cached/deduplicated artifact),
      not two independent runs that happened to agree everywhere.
    * ``constant_shift`` — every per-sample difference is exactly the same
      nonzero value. Real model changes alter *which* samples pass; a uniform
      shift suggests a scoring/normalization change, not a capability change.
    * ``ceiling`` / ``floor`` — a run's mean is above ``ceiling`` (or below
      ``floor``): the benchmark is saturated for that model and deltas on it
      carry little information (and, at the ceiling, suspiciously perfect
      scores are a classic contamination signature).
    * ``near_zero_noise`` — the difference variance is implausibly small
      relative to the score variance (< 1% of the pooled score variance while
      a nonzero delta is claimed): the runs are so correlated that the "two
      models" are likely near-identical systems or share cached outputs.
    """
    a = np.asarray(scores_a, dtype=float)
    b = np.asarray(scores_b, dtype=float)
    flags: list[RedFlag] = []
    if len(a) != len(b) or len(a) == 0:
        return flags

    if np.array_equal(a, b):
        flags.append(
            RedFlag(
                "identical_runs",
                "score vectors are exactly identical — likely the same run counted "
                "twice rather than two independent runs",
            )
        )
        return flags  # remaining flags would be redundant noise

    d = a - b
    if len(d) >= 2 and float(np.std(d)) == 0.0 and float(d[0]) != 0.0:
        flags.append(
            RedFlag(
                "constant_shift",
                f"every per-sample difference is exactly {float(d[0]):+g} — a uniform "
                "shift suggests a scoring/normalization change, not a model change",
            )
        )

    for label, x in (("A", a), ("B", b)):
        m = float(x.mean())
        if m >= ceiling:
            flags.append(
                RedFlag(
                    "ceiling",
                    f"run {label} mean {m:.3f} >= {ceiling:g}: benchmark saturated — "
                    "deltas are uninformative and near-perfect scores are a classic "
                    "contamination signature",
                )
            )
        elif m <= floor:
            flags.append(
                RedFlag(
                    "floor",
                    f"run {label} mean {m:.3f} <= {floor:g}: benchmark is at floor — "
                    "deltas are uninformative at this difficulty",
                )
            )

    pooled_var = 0.5 * (float(np.var(a)) + float(np.var(b)))
    if (
        len(d) >= 2
        and pooled_var > 0
        and float(np.var(d)) < 0.01 * pooled_var
        and abs(float(d.mean())) > 0
        and float(np.std(d)) > 0.0  # distinct from the constant_shift flag
    ):
        flags.append(
            RedFlag(
                "near_zero_noise",
                "difference variance is < 1% of the score variance — the runs are so "
                "correlated they are likely near-identical systems or share cached outputs",
            )
        )
    return flags
