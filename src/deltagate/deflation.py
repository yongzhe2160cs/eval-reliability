"""Selection-bias-aware significance: probabilistic & deflated delta.

When you try N prompt variants / checkpoints / configs and report the best
delta, a naive p-value is wrong: the *best of N* looks significant by
construction. This module ports the Probabilistic / Deflated Sharpe Ratio
machinery of Bailey & Lopez de Prado from the author's ``edgegate`` library
(where it gates trading backtests) and adapts it to eval score deltas.

The mapping: per-sample score differences ``d_i = a_i - b_i`` play the role of
periodic returns, and the **standardized delta** ``mean(d) / std(d)`` plays
the role of the per-period Sharpe ratio. Then:

* :func:`probabilistic_delta` = P(true standardized delta > benchmark), with
  the full skew/kurtosis correction (eval diffs on binary metrics are very
  non-normal, so the higher-moment correction is not optional pedantry).
* :func:`expected_max_std_delta` = the best standardized delta you'd expect
  from pure luck after ``n_trials`` independent tries (Gumbel approximation).
* :func:`deflated_delta` = P(true standardized delta beats that luck
  ceiling) — the multiple-testing-aware "is this delta real?" number.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence

import numpy as np

from ._normal import norm_cdf, norm_ppf

__all__ = [
    "standardized_delta",
    "probabilistic_delta",
    "expected_max_std_delta",
    "deflated_delta",
]


def _diffs(scores_a: Sequence[float], scores_b: Sequence[float]) -> np.ndarray:
    if len(scores_a) != len(scores_b):
        raise ValueError(
            "paired comparison requires aligned, equal-length score vectors "
            f"(got {len(scores_a)} and {len(scores_b)})"
        )
    d = np.asarray(scores_a, dtype=float) - np.asarray(scores_b, dtype=float)
    return d[np.isfinite(d)]


def standardized_delta(scores_a: Sequence[float], scores_b: Sequence[float]) -> float:
    """``mean(d) / std(d, ddof=1)`` of the per-sample differences.

    The effect size in difference-SD units (the paired analogue of Cohen's d_z;
    the paired t-statistic equals ``standardized_delta * sqrt(n)``). NaN when
    undefined (n < 2 or zero difference variance).
    """
    d = _diffs(scores_a, scores_b)
    if d.size < 2:
        return float("nan")
    sd = float(d.std(ddof=1))
    if sd == 0.0:
        return float("nan")
    return float(d.mean()) / sd


def probabilistic_delta(
    scores_a: Sequence[float],
    scores_b: Sequence[float],
    benchmark: float = 0.0,
) -> float:
    """P(true standardized delta > ``benchmark``), higher-moment corrected.

    The PSR formula applied to the per-sample differences ``d``:

        PSR = Phi( (sd_hat - sd*) * sqrt(n - 1)
                   / sqrt(1 - g3 * sd_hat + (g4 - 1)/4 * sd_hat**2) )

    where ``sd_hat`` is the observed standardized delta, ``sd*`` the
    benchmark, ``g3`` the skewness and ``g4`` the (non-excess) kurtosis of the
    differences. Returns a probability in [0, 1]; NaN when undefined.
    """
    d = _diffs(scores_a, scores_b)
    n = d.size
    if n < 4:
        return float("nan")
    sd = float(d.std(ddof=1))
    if sd == 0.0:
        return float("nan")
    sr = float(d.mean()) / sd

    mu = d.mean()
    g3 = float(np.mean(((d - mu) / sd) ** 3))
    g4 = float(np.mean(((d - mu) / sd) ** 4))  # non-excess kurtosis (3 for normal)
    denom = 1.0 - g3 * sr + ((g4 - 1.0) / 4.0) * sr**2
    if denom <= 0.0:
        return float("nan")
    z = (sr - benchmark) * math.sqrt(n - 1) / math.sqrt(denom)
    return norm_cdf(z)


def expected_max_std_delta(n_trials: int, var_trial_deltas: float) -> float:
    """Expected maximum standardized delta across ``n_trials`` luck-only tries.

    Gumbel/extreme-value approximation (the E[max] used by the Deflated Sharpe
    Ratio). ``var_trial_deltas`` is the variance of the standardized deltas
    across the trials. Returns 0.0 for a single trial.
    """
    if n_trials <= 1:
        return 0.0
    euler = 0.5772156649015329
    z = math.sqrt(max(var_trial_deltas, 0.0))
    return z * (
        (1.0 - euler) * norm_ppf(1.0 - 1.0 / n_trials)
        + euler * norm_ppf(1.0 - 1.0 / (n_trials * math.e))
    )


def deflated_delta(
    scores_a: Sequence[float],
    scores_b: Sequence[float],
    n_trials: int,
    var_trial_deltas: float | None = None,
    trial_deltas: Iterable[float] | None = None,
) -> float:
    """P(true standardized delta beats the best expected from ``n_trials`` of luck).

    Use when the reported comparison is the *selected best* of several tries
    (prompt variants, checkpoints, decoding configs, ...). Supply either
    ``var_trial_deltas`` (variance of the standardized deltas across the
    trials) or ``trial_deltas`` (the standardized deltas themselves). If both
    are omitted with ``n_trials > 1`` the result is NaN — the trial variance
    is genuinely required, and guessing it would silently destroy the
    correction.

    A value near 1 means the delta survives the selection-bias correction;
    near 0.5 or below means a best-of-N of pure noise would look this good.
    """
    d = _diffs(scores_a, scores_b)
    if d.size < 4 or n_trials < 1:
        return float("nan")
    if n_trials == 1:
        return probabilistic_delta(scores_a, scores_b, benchmark=0.0)

    if var_trial_deltas is None and trial_deltas is not None:
        ts = np.asarray(list(trial_deltas), dtype=float)
        ts = ts[np.isfinite(ts)]
        if ts.size >= 2:
            var_trial_deltas = float(ts.var(ddof=1))
    if var_trial_deltas is None:
        return float("nan")

    benchmark = expected_max_std_delta(n_trials, var_trial_deltas)
    return probabilistic_delta(scores_a, scores_b, benchmark=benchmark)
