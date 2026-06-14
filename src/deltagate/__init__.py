"""deltagate — statistical validation for LLM/ML eval comparisons.

Most reported eval deltas are noise. deltagate gates them: paired-delta
confidence intervals (the correct paired analysis on shared samples),
BCa bootstrap intervals (including tail percentiles), Holm-Bonferroni and
Benjamini-Hochberg multiplicity control across a suite, selection-bias-aware
probabilistic/deflated significance, power / minimum-sample guidance, and
noise diagnostics with contamination red flags.

Quickstart::

    import deltagate as dg
    report = dg.evaluate_comparison(scores_a, scores_b, name="mmlu")
    print(report.render())

The core (numpy + stdlib only) is framework-agnostic; adapters for Inspect AI,
lm-evaluation-harness, and raw CSV/JSON live in :mod:`deltagate.adapters`.
"""

from .bootstrap import bootstrap_ci, bootstrap_delta_ci, percentile_stat
from .deflation import (
    deflated_delta,
    expected_max_std_delta,
    probabilistic_delta,
    standardized_delta,
)
from .diagnostics import RedFlag, minimum_detectable_delta, red_flags, variance_components
from .mcnemar import McNemarResult, is_binary, mcnemar_from_scores, mcnemar_test
from .multiplicity import MultipleComparison, benjamini_hochberg, holm_bonferroni
from .paired import align_paired, paired_delta
from .power import min_samples_for_delta, power_for_samples
from .report import ComparisonReport, SuiteReport, evaluate_comparison, reliability_report

__version__ = "0.1.1"

__all__ = [
    "__version__",
    # paired
    "paired_delta",
    "align_paired",
    # multiplicity
    "holm_bonferroni",
    "benjamini_hochberg",
    "MultipleComparison",
    # power
    "min_samples_for_delta",
    "power_for_samples",
    # bootstrap
    "bootstrap_ci",
    "bootstrap_delta_ci",
    "percentile_stat",
    # deflation
    "standardized_delta",
    "probabilistic_delta",
    "expected_max_std_delta",
    "deflated_delta",
    # diagnostics
    "variance_components",
    "minimum_detectable_delta",
    "red_flags",
    "RedFlag",
    # mcnemar (binary single-shot)
    "mcnemar_test",
    "mcnemar_from_scores",
    "McNemarResult",
    "is_binary",
    # report
    "evaluate_comparison",
    "reliability_report",
    "ComparisonReport",
    "SuiteReport",
]
