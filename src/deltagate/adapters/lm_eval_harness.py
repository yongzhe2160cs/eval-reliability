"""lm-evaluation-harness adapter: per-sample scores from ``--log_samples`` output.

EleutherAI's lm-evaluation-harness writes, when run with ``--log_samples``, a
per-task ``samples_<task>_<timestamp>.jsonl`` file in which each line is one
document with its metric values (e.g. ``"acc": 1.0``, ``"exact_match": 0.0``)
and a ``doc_id``. The aggregate ``results.json`` alone is *not enough* for a
paired analysis — pairing needs per-sample scores, which is exactly why this
adapter reads the samples file.

Pure stdlib — this adapter does not import ``lm_eval``.
"""

from __future__ import annotations

import json
from pathlib import Path

__all__ = ["LMEvalHarnessAdapter"]


class LMEvalHarnessAdapter:
    """Adapter for lm-evaluation-harness ``--log_samples`` JSONL files."""

    def __init__(self, metric: str = "acc") -> None:
        """``metric`` is the per-sample metric key to extract (e.g. ``acc``,
        ``acc_norm``, ``exact_match``)."""
        self.metric = metric

    def load(self, source: str | Path) -> dict[object, float]:
        path = Path(source)
        scores: dict[object, float] = {}
        with path.open() as fh:
            for line_no, line in enumerate(fh, start=1):
                line = line.strip()
                if not line:
                    continue
                record = json.loads(line)
                if "doc_id" not in record:
                    raise ValueError(f"{path}:{line_no}: record has no 'doc_id'")
                if self.metric not in record:
                    raise KeyError(
                        f"{path}:{line_no}: record has no metric {self.metric!r} "
                        f"(numeric keys present: "
                        f"{[k for k, v in record.items() if isinstance(v, (int, float))]})"
                    )
                key = record["doc_id"]
                if key in scores:
                    raise ValueError(f"{path}:{line_no}: duplicate doc_id {key!r}")
                value = record[self.metric]
                # acc may arrive as [value] in some harness versions
                if isinstance(value, list) and len(value) == 1:
                    value = value[0]
                scores[key] = float(value)
        if not scores:
            raise ValueError(f"{path}: no samples found")
        return scores
