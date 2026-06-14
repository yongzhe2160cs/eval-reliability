"""Paired-delta confidence interval and significance test.

The single most common statistical error in eval reporting: two models are run
on the **same** samples, but the comparison is analysed as if the two score
vectors were independent. They are *paired*. The correct standard error of the
mean delta is the standard deviation of the per-sample *differences* divided
by sqrt(n) — the per-sample difficulty shared by both models cancels in the
difference instead of inflating the error bar. For positively-correlated
scores (the usual case: both models find the same questions hard) the paired
error bar is dramatically tighter, and the independent-samples analysis both
overstates uncertainty *and* invites cherry-picking.

Ported from the eval-reliability toolkit the author contributed to Inspect AI
(UK AISI), made framework-agnostic.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Literal

import numpy as np

from ._normal import norm_cdf, norm_ppf, two_sided_p

__all__ = ["paired_delta", "align_paired"]

Alternative = Literal["two-sided", "greater", "less"]


def _clustered_diff_stderr(diffs: np.ndarray, labels: np.ndarray) -> float:
    """Cluster-robust standard error of the mean per-sample *difference*.

    Same finite-cluster-corrected estimator as
    :func:`deltagate.variance_components`, but applied to the differences
    ``d_i`` rather than a single model's scores — this is the quantity that
    becomes wrong when epochs/templates induce within-cluster correlation in the
    delta. Returns 0.0 when there are fewer than two clusters (SE undefined).
    """
    n = len(diffs)
    unique = np.unique(labels)
    c = len(unique)
    if c < 2:
        return 0.0
    mean = float(diffs.mean())
    clustered_var = 0.0
    for label in unique:
        e = diffs[labels == label] - mean
        s = float(e.sum())
        clustered_var += s * s  # sum_i sum_j e_i e_j within the cluster
    return float(np.sqrt(clustered_var * c / (c - 1)) / n)


def _p_value(z_stat: float, alternative: Alternative) -> float:
    if alternative == "two-sided":
        return two_sided_p(z_stat)
    elif alternative == "greater":
        return 1.0 - norm_cdf(z_stat)
    elif alternative == "less":
        return norm_cdf(z_stat)
    raise ValueError(
        f"Unknown alternative {alternative!r} (expected 'two-sided', 'greater', or 'less')"
    )


def paired_delta(
    scores_a: Sequence[float],
    scores_b: Sequence[float],
    level: float = 0.95,
    alternative: Alternative = "two-sided",
    clusters: Sequence[object] | None = None,
) -> dict[str, float]:
    """Paired CI + significance test for a per-sample score delta.

    Computes ``delta = mean(a_i - b_i)`` with its paired standard error, a
    two-sided ``level`` confidence interval, and a test against ``delta = 0``
    — all from the per-sample *differences*. The vectors must already be
    aligned by sample (see :func:`align_paired`).

    Args:
        scores_a: Per-sample scores for model/run A.
        scores_b: Per-sample scores for model/run B, aligned element-wise.
        level: Confidence level in (0, 1). Default 0.95.
        alternative: Alternative hypothesis for ``p_value``: ``"two-sided"``
            (default), ``"greater"`` (A beats B), or ``"less"``. The interval
            is always the two-sided ``level`` interval.
        clusters: Optional per-pair cluster labels (e.g. template, document, or
            question group). When given, the standard error — and therefore the
            CI and p-value — is the **cluster-robust** SE of the mean
            *difference*, which accounts for within-cluster correlation in the
            delta that the i.i.d. SE ignores. The returned mapping then also
            carries ``stderr_iid`` (the uncorrected SE) and ``design_effect``
            (``(stderr_clustered / stderr_iid) ** 2``: >1 means effectively
            fewer independent pairs than ``n``).

    Returns:
        Mapping with ``delta`` (mean A − B), ``stderr`` (paired SE),
        ``lower``/``upper`` (CI bounds), ``p_value``, and ``n`` (pairs). With
        ``clusters`` set it also includes ``stderr_iid`` and ``design_effect``.
    """
    if not 0.0 < level < 1.0:
        raise ValueError(f"level must be in the open interval (0, 1), got {level}")
    if len(scores_a) != len(scores_b):
        raise ValueError(
            "paired_delta requires aligned, equal-length score vectors "
            f"(got {len(scores_a)} and {len(scores_b)}); align by sample id first"
        )
    if clusters is not None and len(clusters) != len(scores_a):
        raise ValueError(
            f"clusters must have one label per pair (got {len(clusters)} for {len(scores_a)} pairs)"
        )

    diffs = np.asarray(scores_a, dtype=float) - np.asarray(scores_b, dtype=float)
    n = len(diffs)
    delta = float(np.mean(diffs)) if n > 0 else 0.0

    if n < 2:
        # SE (and thus interval/test) undefined for < 2 pairs: collapse to point.
        out = {
            "delta": delta,
            "stderr": 0.0,
            "lower": delta,
            "upper": delta,
            "p_value": 1.0,
            "n": float(n),
        }
        if clusters is not None:
            out["stderr_iid"] = 0.0
            out["design_effect"] = 0.0
        return out

    se_iid = float(np.std(diffs, ddof=1) / np.sqrt(n))
    if clusters is not None:
        se = _clustered_diff_stderr(diffs, np.asarray(clusters))
        design_effect = (se / se_iid) ** 2 if se_iid > 0 else 0.0
    else:
        se = se_iid
    z = norm_ppf(1.0 - (1.0 - level) / 2.0)

    if se == 0.0:
        # All differences identical: zero observed noise. Point interval; the
        # test is degenerate (zero delta -> not significant, constant nonzero
        # delta -> "infinitely" significant).
        out = {
            "delta": delta,
            "stderr": 0.0,
            "lower": delta,
            "upper": delta,
            "p_value": 1.0 if delta == 0.0 else 0.0,
            "n": float(n),
        }
        if clusters is not None:
            out["stderr_iid"] = se_iid
            out["design_effect"] = design_effect
        return out

    z_stat = delta / se
    out = {
        "delta": delta,
        "stderr": se,
        "lower": float(delta - z * se),
        "upper": float(delta + z * se),
        "p_value": _p_value(z_stat, alternative),
        "n": float(n),
    }
    if clusters is not None:
        out["stderr_iid"] = se_iid
        out["design_effect"] = design_effect
    return out


def align_paired(
    scores_a: Mapping[object, float],
    scores_b: Mapping[object, float],
) -> tuple[list[float], list[float]]:
    """Align two ``{sample_id: score}`` mappings into paired score vectors.

    Returns ``(values_a, values_b)`` ordered by the sample ids common to both,
    suitable for :func:`paired_delta`. Raises if the two id sets differ — a
    paired comparison requires the same samples on both sides (silently
    intersecting would hide a mis-matched eval run).
    """
    if scores_a.keys() != scores_b.keys():
        only_a = sorted(map(str, scores_a.keys() - scores_b.keys()))
        only_b = sorted(map(str, scores_b.keys() - scores_a.keys()))
        raise ValueError(
            "paired comparison requires identical sample ids on both sides; "
            f"only in A: {only_a[:5]}, only in B: {only_b[:5]}"
        )
    ids = sorted(scores_a.keys(), key=str)
    return [float(scores_a[i]) for i in ids], [float(scores_b[i]) for i in ids]
