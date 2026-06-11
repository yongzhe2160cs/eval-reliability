"""High-level API: one call from two runs (or a suite) to a reliability verdict.

:func:`evaluate_comparison` takes two aligned score vectors (or two
``{sample_id: score}`` mappings) and returns a :class:`ComparisonReport` that
decomposes into the paired delta CI, a BCa bootstrap CI, the
selection-bias-aware probabilistic/deflated delta, power context (the minimum
delta this sample size could even detect), and red-flag diagnostics.

:func:`reliability_report` runs a whole suite of task comparisons and applies
Holm-Bonferroni (family-wise) and Benjamini-Hochberg (FDR) corrections across
the tasks, so "wins on 7 of 12 tasks" becomes "wins survive correction on k".
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np

from .bootstrap import bootstrap_delta_ci
from .deflation import deflated_delta, probabilistic_delta, standardized_delta
from .diagnostics import RedFlag, minimum_detectable_delta, red_flags
from .multiplicity import MultipleComparison, benjamini_hochberg, holm_bonferroni
from .paired import align_paired, paired_delta

__all__ = ["ComparisonReport", "SuiteReport", "evaluate_comparison", "reliability_report"]


@dataclass
class ComparisonReport:
    """Decomposable reliability verdict for one paired model comparison."""

    name: str
    n: int
    mean_a: float
    mean_b: float
    delta: float
    paired: dict[str, float]
    bootstrap: dict[str, float]
    std_delta: float
    prob_real: float
    deflated: float | None
    n_trials: int
    min_detectable: float
    flags: list[RedFlag] = field(default_factory=list)
    alpha: float = 0.05

    @property
    def p_value(self) -> float:
        """Paired two-sided p-value for delta = 0."""
        return self.paired["p_value"]

    @property
    def significant(self) -> bool:
        """Naive (single-test) significance: paired p < alpha AND the BCa CI
        excludes zero. Does NOT account for suite-level multiplicity — see
        :func:`reliability_report` — but does account for ``n_trials``
        selection when ``deflated`` is available (must also be > 1 - alpha)."""
        basic = self.p_value < self.alpha and (
            self.bootstrap["lower"] > 0 or self.bootstrap["upper"] < 0
        )
        if self.deflated is not None and np.isfinite(self.deflated):
            return basic and self.deflated > 1 - self.alpha
        return basic

    @property
    def underpowered(self) -> bool:
        """True when |observed delta| is below the minimum detectable delta."""
        return abs(self.delta) < self.min_detectable

    @property
    def deflation_applied(self) -> bool:
        """True when a best-of-N selection correction was actually computed.

        ``n_trials > 1`` alone is not enough: without the trial deltas/variance
        the deflated probability is NaN (we refuse to guess), and the verdict
        must not claim selection survival it never tested.
        """
        return self.n_trials > 1 and self.deflated is not None and bool(np.isfinite(self.deflated))

    def verdict(self) -> str:
        """One-line plain-English verdict."""
        if any(f.name == "identical_runs" for f in self.flags):
            return "INVALID: the two runs are identical — nothing to compare"
        if self.significant:
            if self.deflation_applied:
                qualifier = f" (survives best-of-{self.n_trials} selection)"
            elif self.n_trials > 1:
                qualifier = (
                    f" — WARNING: best-of-{self.n_trials} correction requested but "
                    "trial deltas were not supplied, so this is UNCORRECTED for selection"
                )
            else:
                qualifier = ""
            return f"REAL at alpha={self.alpha:g}: delta {self.delta:+.4f}{qualifier}"
        if self.underpowered:
            return (
                f"UNRESOLVED: |delta| {abs(self.delta):.4f} is below the minimum "
                f"detectable delta {self.min_detectable:.4f} at n={self.n} — "
                "more samples needed, not more discussion"
            )
        return f"NOT DISTINGUISHABLE FROM NOISE: delta {self.delta:+.4f} (p={self.p_value:.3f})"

    def render(self) -> str:
        """Multi-line human-readable report."""
        lines = [
            f"== {self.name} ==",
            f"  n={self.n}  mean A={self.mean_a:.4f}  mean B={self.mean_b:.4f}  "
            f"delta={self.delta:+.4f}",
            f"  paired 95% CI [{self.paired['lower']:+.4f}, {self.paired['upper']:+.4f}]  "
            f"p={self.p_value:.4g}  (paired SE {self.paired['stderr']:.4f})",
            f"  BCa bootstrap CI [{self.bootstrap['lower']:+.4f}, {self.bootstrap['upper']:+.4f}]",
            f"  standardized delta={self.std_delta:.3f}  P(real)={self.prob_real:.3f}"
            + (
                f"  deflated(best-of-{self.n_trials})={self.deflated:.3f}"
                if self.deflated is not None
                else ""
            ),
            f"  min detectable delta at n={self.n}: {self.min_detectable:.4f}"
            + ("  ** observed delta is below this **" if self.underpowered else ""),
        ]
        for flag in self.flags:
            lines.append(f"  RED FLAG [{flag.name}]: {flag.message}")
        lines.append(f"  verdict: {self.verdict()}")
        return "\n".join(lines)


ScoresLike = Sequence[float] | Mapping[object, float]


def _coerce(scores_a: ScoresLike, scores_b: ScoresLike) -> tuple[list[float], list[float]]:
    if isinstance(scores_a, Mapping) and isinstance(scores_b, Mapping):
        return align_paired(scores_a, scores_b)
    if isinstance(scores_a, Mapping) or isinstance(scores_b, Mapping):
        raise TypeError(
            "scores_a and scores_b must both be sequences (already aligned) or "
            "both be {sample_id: score} mappings (aligned by id)"
        )
    return [float(v) for v in scores_a], [float(v) for v in scores_b]


def evaluate_comparison(
    scores_a: ScoresLike,
    scores_b: ScoresLike,
    name: str = "comparison",
    level: float = 0.95,
    alpha: float = 0.05,
    n_trials: int = 1,
    trial_deltas: Sequence[float] | None = None,
    n_boot: int = 5000,
    seed: int = 0,
) -> ComparisonReport:
    """Full reliability verdict for one A-vs-B comparison on the same samples.

    Args:
        scores_a: Per-sample scores for model A — a sequence already aligned
            with ``scores_b``, or a ``{sample_id: score}`` mapping.
        scores_b: Per-sample scores for model B (same form as ``scores_a``).
        name: Label for the comparison (e.g. the task name).
        level: Confidence level for intervals.
        alpha: Significance level for the verdict.
        n_trials: How many variants were tried before reporting this one
            (prompts, checkpoints, configs). With ``n_trials > 1`` the verdict
            additionally requires the deflated delta to clear ``1 - alpha``.
        trial_deltas: Standardized deltas of the other trials (used to
            estimate the trial variance for deflation). Optional.
        n_boot: Bootstrap resamples for the BCa interval.
        seed: RNG seed for the bootstrap.
    """
    a, b = _coerce(scores_a, scores_b)
    pd_ = paired_delta(a, b, level=level)
    boot = bootstrap_delta_ci(a, b, level=level, method="bca", n_boot=n_boot, seed=seed)
    sd = standardized_delta(a, b)
    prob = probabilistic_delta(a, b)
    defl = (
        deflated_delta(a, b, n_trials=n_trials, trial_deltas=trial_deltas) if n_trials > 1 else None
    )
    diffs = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    sd_diff = float(np.std(diffs, ddof=1)) if len(diffs) > 1 else 0.0
    mdd = minimum_detectable_delta(len(a), sd_diff, alpha=alpha) if sd_diff > 0 else 0.0
    return ComparisonReport(
        name=name,
        n=len(a),
        mean_a=float(np.mean(a)) if a else 0.0,
        mean_b=float(np.mean(b)) if b else 0.0,
        delta=pd_["delta"],
        paired=pd_,
        bootstrap=boot,
        std_delta=sd,
        prob_real=prob,
        deflated=defl,
        n_trials=n_trials,
        min_detectable=mdd,
        flags=red_flags(a, b),
        alpha=alpha,
    )


@dataclass
class SuiteReport:
    """Suite-level verdict: per-task reports + multiplicity-corrected survivors."""

    tasks: dict[str, ComparisonReport]
    holm: MultipleComparison
    bh: MultipleComparison
    alpha: float

    @property
    def naive_wins(self) -> list[str]:
        """Tasks 'won' by naive per-task significance (no correction)."""
        return [t for t, r in self.tasks.items() if r.significant]

    @property
    def holm_survivors(self) -> list[str]:
        """Tasks whose deltas survive family-wise (Holm) correction."""
        names = list(self.tasks)
        return [names[i] for i, rej in enumerate(self.holm.rejected) if rej]

    @property
    def bh_survivors(self) -> list[str]:
        """Tasks whose deltas survive FDR (Benjamini-Hochberg) correction."""
        names = list(self.tasks)
        return [names[i] for i, rej in enumerate(self.bh.rejected) if rej]

    def render(self) -> str:
        lines: list[str] = []
        for report in self.tasks.values():
            lines.append(report.render())
            lines.append("")
        names = list(self.tasks)
        lines.append(f"== suite: {len(names)} tasks, alpha={self.alpha:g} ==")
        lines.append(f"  naive per-task 'wins'        : {len(self.naive_wins)} {self.naive_wins}")
        lines.append(
            f"  survive Holm (family-wise)   : {len(self.holm_survivors)} {self.holm_survivors}"
        )
        lines.append(
            f"  survive Benjamini-Hochberg   : {len(self.bh_survivors)} {self.bh_survivors}"
        )
        return "\n".join(lines)


def reliability_report(
    suite: Mapping[str, tuple[ScoresLike, ScoresLike]],
    level: float = 0.95,
    alpha: float = 0.05,
    n_boot: int = 5000,
    seed: int = 0,
) -> SuiteReport:
    """Compare two models across a suite of tasks with multiplicity control.

    Args:
        suite: ``{task_name: (scores_a, scores_b)}`` — each entry as accepted
            by :func:`evaluate_comparison`.
        level / alpha / n_boot / seed: As in :func:`evaluate_comparison`.

    Returns:
        A :class:`SuiteReport` with per-task :class:`ComparisonReport`s plus
        Holm-Bonferroni and Benjamini-Hochberg corrections over the per-task
        paired p-values (input order preserved).
    """
    tasks = {
        name: evaluate_comparison(
            a, b, name=name, level=level, alpha=alpha, n_boot=n_boot, seed=seed
        )
        for name, (a, b) in suite.items()
    }
    pvalues = [r.p_value for r in tasks.values()]
    return SuiteReport(
        tasks=tasks,
        holm=holm_bonferroni(pvalues, alpha=alpha),
        bh=benjamini_hochberg(pvalues, alpha=alpha),
        alpha=alpha,
    )
