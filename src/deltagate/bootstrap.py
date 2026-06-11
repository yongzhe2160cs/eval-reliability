"""Bootstrap confidence intervals: percentile and BCa (bias-corrected & accelerated).

The normal-approximation CI in :func:`deltagate.paired_delta` is fine for the
mean of many samples. It is *not* fine for skewed statistics or tail
percentiles (e.g. "p95 score", "worst-decile accuracy"), where the sampling
distribution is asymmetric. BCa (Efron 1987) corrects the percentile bootstrap
for median bias (``z0``) and for the statistic's variance changing with the
parameter (acceleration ``a``, estimated by jackknife) — it is
second-order-accurate where the plain percentile interval is only first-order.

Two entry points:

* :func:`bootstrap_ci` — CI for any statistic of a single score vector.
* :func:`bootstrap_delta_ci` — CI for a statistic of the per-sample
  *differences* of a paired comparison (resampling pairs, preserving pairing).

The discrete-statistic tie handling in ``z0`` (counting half of exact ties)
matters for eval data: binary accuracy makes bootstrap distributions lumpy,
and the naive "proportion strictly less" rule biases ``z0`` on ties.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Literal

import numpy as np

from ._normal import norm_cdf, norm_ppf

__all__ = ["bootstrap_ci", "bootstrap_delta_ci", "percentile_stat"]

Statistic = Callable[[np.ndarray], float]
Method = Literal["percentile", "bca"]


def percentile_stat(q: float) -> Statistic:
    """A statistic callable for the q-th percentile (q in [0, 100])."""
    if not 0.0 <= q <= 100.0:
        raise ValueError(f"q must be in [0, 100], got {q}")

    def stat(x: np.ndarray) -> float:
        return float(np.percentile(x, q))

    stat.__name__ = f"p{q:g}"
    return stat


def _mean(x: np.ndarray) -> float:
    return float(np.mean(x))


def _jackknife_acceleration(x: np.ndarray, statistic: Statistic) -> float:
    """Acceleration constant ``a`` from the jackknife skewness of the statistic."""
    n = len(x)
    theta = np.empty(n, dtype=float)
    mask = np.ones(n, dtype=bool)
    for i in range(n):
        mask[i] = False
        theta[i] = statistic(x[mask])
        mask[i] = True
    d = theta.mean() - theta
    denom = float(np.sum(d * d)) ** 1.5
    if denom == 0.0:
        return 0.0
    return float(np.sum(d**3)) / (6.0 * denom)


def _bca_bounds(
    boot: np.ndarray, theta_hat: float, accel: float, level: float
) -> tuple[float, float]:
    """BCa-adjusted quantile positions -> interval bounds from the bootstrap dist."""
    b = len(boot)
    # Median-bias correction; half-weight exact ties so discrete statistics
    # (binary accuracy!) don't bias z0 toward one side.
    prop = (np.sum(boot < theta_hat) + 0.5 * np.sum(boot == theta_hat)) / b
    prop = min(max(prop, 1.0 / (2.0 * b)), 1.0 - 1.0 / (2.0 * b))  # clamp off 0/1
    z0 = norm_ppf(float(prop))

    alpha = 1.0 - level
    lo_z, hi_z = norm_ppf(alpha / 2.0), norm_ppf(1.0 - alpha / 2.0)

    def adjusted(zq: float) -> float:
        denom = 1.0 - accel * (z0 + zq)
        if denom <= 0.0:  # acceleration pathologically large: fall back unadjusted
            return norm_cdf(z0 + zq)
        return norm_cdf(z0 + (z0 + zq) / denom)

    a1, a2 = adjusted(lo_z), adjusted(hi_z)
    return float(np.quantile(boot, a1)), float(np.quantile(boot, a2))


def bootstrap_ci(
    scores: Sequence[float],
    statistic: Statistic = _mean,
    level: float = 0.95,
    method: Method = "bca",
    n_boot: int = 5000,
    seed: int = 0,
) -> dict[str, float]:
    """Bootstrap CI for ``statistic`` of a score vector.

    Args:
        scores: Per-sample scores.
        statistic: Callable mapping a 1-D array to a float. Default: mean.
            Use :func:`percentile_stat` for tail percentiles.
        level: Confidence level in (0, 1).
        method: ``"bca"`` (default; second-order accurate) or ``"percentile"``.
        n_boot: Number of bootstrap resamples.
        seed: RNG seed (resampling is deterministic given the seed).

    Returns:
        Mapping with ``estimate``, ``lower``, ``upper``, ``level``, ``n``.
    """
    if not 0.0 < level < 1.0:
        raise ValueError(f"level must be in the open interval (0, 1), got {level}")
    x = np.asarray(scores, dtype=float)
    n = len(x)
    theta_hat = statistic(x) if n else 0.0
    if n < 2:
        return {
            "estimate": theta_hat,
            "lower": theta_hat,
            "upper": theta_hat,
            "level": level,
            "n": float(n),
        }

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot = np.array([statistic(x[row]) for row in idx], dtype=float)
    boot = boot[np.isfinite(boot)]
    if boot.size == 0 or float(boot.min()) == float(boot.max()):
        return {
            "estimate": theta_hat,
            "lower": theta_hat,
            "upper": theta_hat,
            "level": level,
            "n": float(n),
        }

    alpha = 1.0 - level
    if method == "percentile":
        lower = float(np.quantile(boot, alpha / 2.0))
        upper = float(np.quantile(boot, 1.0 - alpha / 2.0))
    elif method == "bca":
        accel = _jackknife_acceleration(x, statistic)
        lower, upper = _bca_bounds(boot, theta_hat, accel, level)
    else:
        raise ValueError(f"Unknown method {method!r} (expected 'percentile' or 'bca')")

    return {
        "estimate": float(theta_hat),
        "lower": lower,
        "upper": upper,
        "level": level,
        "n": float(n),
    }


def bootstrap_delta_ci(
    scores_a: Sequence[float],
    scores_b: Sequence[float],
    statistic: Statistic = _mean,
    level: float = 0.95,
    method: Method = "bca",
    n_boot: int = 5000,
    seed: int = 0,
) -> dict[str, float]:
    """Bootstrap CI for ``statistic`` of the per-sample differences (paired).

    Resamples *pairs* (indices), preserving the pairing structure, then applies
    ``statistic`` to the resampled difference vector. With the default mean
    statistic this is the bootstrap analogue of :func:`deltagate.paired_delta`;
    with :func:`percentile_stat` it gives e.g. a CI for the p10 of the
    per-sample deltas ("how bad are the regressions in the tail?").
    """
    if len(scores_a) != len(scores_b):
        raise ValueError(
            "bootstrap_delta_ci requires aligned, equal-length score vectors "
            f"(got {len(scores_a)} and {len(scores_b)})"
        )
    diffs = np.asarray(scores_a, dtype=float) - np.asarray(scores_b, dtype=float)
    return bootstrap_ci(
        diffs, statistic=statistic, level=level, method=method, n_boot=n_boot, seed=seed
    )
