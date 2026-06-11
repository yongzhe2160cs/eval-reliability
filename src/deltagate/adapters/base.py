"""Adapter protocol: turn a framework's eval output into ``{sample_id: score}``.

The core statistics are framework-agnostic; an adapter's only job is to
extract per-sample scores keyed by a stable sample id, so two runs can be
*paired* by id. Implement :class:`ScoresAdapter` (a single ``load`` method)
for a new framework without touching the core.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Protocol, runtime_checkable

from ..report import ComparisonReport, evaluate_comparison

__all__ = ["ScoresAdapter", "compare_runs"]


@runtime_checkable
class ScoresAdapter(Protocol):
    """Anything that can load one eval run into ``{sample_id: score}``."""

    def load(self, source: object) -> Mapping[object, float]:  # pragma: no cover
        ...


def compare_runs(
    adapter: ScoresAdapter,
    source_a: object,
    source_b: object,
    name: str = "comparison",
    **kwargs: object,
) -> ComparisonReport:
    """Load two runs through ``adapter`` and run the full paired comparison.

    Extra keyword arguments are forwarded to
    :func:`deltagate.evaluate_comparison` (``level``, ``alpha``, ``n_trials``,
    ``n_boot``, ``seed``, ...).
    """
    scores_a = dict(adapter.load(source_a))
    scores_b = dict(adapter.load(source_b))
    return evaluate_comparison(scores_a, scores_b, name=name, **kwargs)  # type: ignore[arg-type]
