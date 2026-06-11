"""Framework adapters: eval outputs -> {sample_id: score} for paired analysis."""

from .base import ScoresAdapter, compare_runs
from .inspect_ai import InspectLogAdapter
from .lm_eval_harness import LMEvalHarnessAdapter
from .raw import RawScoresAdapter

__all__ = [
    "ScoresAdapter",
    "compare_runs",
    "RawScoresAdapter",
    "InspectLogAdapter",
    "LMEvalHarnessAdapter",
]
