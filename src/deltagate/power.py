"""Power analysis: how many samples before a delta of a given size is trustworthy.

Eval sample sizes are usually chosen by habit (or by what fits a budget), then
deltas far below the detectable threshold get reported as findings. These
helpers answer the two questions that should precede any comparison: the
paired sample size needed to detect a delta of size ``d`` at a target power,
and the power a given ``n`` actually buys you.

Ported from the eval-reliability toolkit the author contributed to Inspect AI.
The textbook reference point: detecting a standardized effect of d/sd = 0.5 at
alpha=0.05 (two-sided) with 80% power needs n = 32 pairs.
"""

from __future__ import annotations

import math
from typing import Literal

from ._normal import norm_cdf, norm_ppf

__all__ = ["min_samples_for_delta", "power_for_samples"]

Alternative = Literal["two-sided", "greater", "less"]


def _z_alpha(alpha: float, alternative: Alternative) -> float:
    return norm_ppf(1.0 - (alpha / 2.0 if alternative == "two-sided" else alpha))


def min_samples_for_delta(
    delta: float,
    sd_diff: float,
    power: float = 0.8,
    alpha: float = 0.05,
    alternative: Alternative = "two-sided",
) -> int:
    """Minimum paired sample size to detect a delta of size ``delta``.

    Normal-approximation power formula for a one-sample/paired mean test:

        n = ceil( ( (z_a + z_b) * sd_diff / |delta| ) ** 2 )

    where ``z_a`` is the level quantile and ``z_b = Phi^-1(power)``.
    ``sd_diff`` is the standard deviation of the per-sample *differences* (the
    same quantity that drives :func:`deltagate.paired_delta`); estimate it from
    a pilot run. For a paired binary metric, ``sd_diff = sqrt(r_ab + r_ba)``
    approximately, where ``r_ab``/``r_ba`` are the disagreement rates.

    Args:
        delta: Target effect size (mean per-sample difference). Nonzero.
        sd_diff: Standard deviation of per-sample differences. Positive.
        power: Desired power in (0, 1). Default 0.8.
        alpha: Significance level in (0, 1). Default 0.05.
        alternative: ``"two-sided"`` (default) or one-sided.

    Returns:
        The smallest integer number of paired samples.
    """
    if delta == 0.0:
        raise ValueError("delta must be nonzero (cannot size for a zero effect)")
    if sd_diff <= 0.0:
        raise ValueError(f"sd_diff must be positive, got {sd_diff}")
    if not 0.0 < power < 1.0:
        raise ValueError(f"power must be in the open interval (0, 1), got {power}")
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must be in the open interval (0, 1), got {alpha}")

    z_a = _z_alpha(alpha, alternative)
    z_b = norm_ppf(power)
    n = ((z_a + z_b) * sd_diff / abs(delta)) ** 2
    return int(math.ceil(n))


def power_for_samples(
    n: int,
    delta: float,
    sd_diff: float,
    alpha: float = 0.05,
    alternative: Alternative = "two-sided",
) -> float:
    """Power to detect ``delta`` with ``n`` paired samples (normal approximation).

    The inverse of :func:`min_samples_for_delta`:

        power = Phi( |delta| * sqrt(n) / sd_diff - z_a )
    """
    if n < 1:
        raise ValueError(f"n must be >= 1, got {n}")
    if delta == 0.0:
        raise ValueError("delta must be nonzero")
    if sd_diff <= 0.0:
        raise ValueError(f"sd_diff must be positive, got {sd_diff}")
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must be in the open interval (0, 1), got {alpha}")

    z_a = _z_alpha(alpha, alternative)
    ncp = abs(delta) * math.sqrt(n) / sd_diff
    return norm_cdf(ncp - z_a)
