"""Inspect AI log adapter: per-sample scores from an Inspect eval log.

Reads Inspect's JSON eval-log format (``--log-format json``, or a ``.eval``
zip archive, whose main entry is the same JSON document) and extracts
``{sample_id: score}`` for a chosen scorer. String score values are mapped the
same way Inspect's ``value_to_float()`` does: ``"C"`` (correct) -> 1.0,
``"I"`` (incorrect) -> 0.0, ``"P"`` (partial) -> 0.5, ``"N"`` (no answer) ->
0.0; numeric and boolean values are cast to float.

When a log has multiple epochs per sample, the per-epoch scores of each sample
are reduced to a single per-sample score (mean by default) before the scores
are returned for pairing -- see ``epoch_reduction``.

Pure stdlib — this adapter does not import ``inspect_ai``.
"""

from __future__ import annotations

import json
import zipfile
from logging import getLogger
from pathlib import Path

logger = getLogger(__name__)

__all__ = ["InspectLogAdapter"]

_VALUE_MAP = {"C": 1.0, "I": 0.0, "P": 0.5, "N": 0.0}


def _score_to_float(value: object) -> float:
    if isinstance(value, str):
        if value in _VALUE_MAP:
            return _VALUE_MAP[value]
        return float(value)  # numeric strings; anything else raises ValueError
    if isinstance(value, bool):
        return 1.0 if value else 0.0
    if isinstance(value, (int, float)):
        return float(value)
    raise ValueError(f"cannot convert Inspect score value {value!r} to float")


class InspectLogAdapter:
    """Adapter for Inspect AI eval logs (JSON or ``.eval`` zip)."""

    def __init__(self, scorer: str | None = None, epoch_reduction: str = "mean") -> None:
        """``scorer`` picks which scorer's value to read when a sample has
        several; default (None) uses the first scorer on each sample.

        ``epoch_reduction`` controls how multiple epochs of the *same* sample are
        collapsed to ONE per-sample score before pairing: ``"mean"`` (default)
        averages them, ``"first"`` keeps the first epoch seen. Multi-epoch logs
        must be reduced to one score per sample *before* any paired delta is
        computed — pairing at the raw per-epoch level would treat each epoch as
        an independent sample, inflating ``n`` and leaking within-sample
        correlation into the paired standard error.
        """
        if epoch_reduction not in ("mean", "first"):
            raise ValueError(f"epoch_reduction must be 'mean' or 'first', got {epoch_reduction!r}")
        self.scorer = scorer
        self.epoch_reduction = epoch_reduction

    def load(self, source: str | Path) -> dict[object, float]:
        path = Path(source)
        log = self._read_log(path)
        samples = log.get("samples")
        if not samples:
            raise ValueError(f"{path}: no samples in log (was it written with samples?)")
        # Collect every per-epoch score under its true sample id, then reduce to
        # one score per sample. The previous behaviour keyed extra epochs as
        # ``(sample_id, epoch)`` pseudo-samples, which silently mis-paired epochs
        # across runs and corrupted the paired SE.
        per_sample: dict[object, list[float]] = {}
        seen_epochs: dict[object, set[object]] = {}
        for sample in samples:
            sample_id = sample.get("id")
            epoch = sample.get("epoch", 1)
            sample_scores = sample.get("scores") or {}
            if not sample_scores:
                continue
            if self.scorer is not None:
                if self.scorer not in sample_scores:
                    raise KeyError(
                        f"{path}: sample {sample_id!r} has no scorer {self.scorer!r} "
                        f"(has: {list(sample_scores)})"
                    )
                block = sample_scores[self.scorer]
            else:
                block = next(iter(sample_scores.values()))
            epochs = seen_epochs.setdefault(sample_id, set())
            if epoch in epochs:
                # Same (sample_id, epoch) twice is a genuine duplicate, not
                # multi-epoch data — still an error.
                raise ValueError(f"{path}: duplicate sample id {sample_id!r} at epoch {epoch!r}")
            epochs.add(epoch)
            per_sample.setdefault(sample_id, []).append(_score_to_float(block.get("value")))
        if not per_sample:
            raise ValueError(f"{path}: no scored samples found")

        multi = sum(1 for vals in per_sample.values() if len(vals) > 1)
        if multi:
            logger.warning(
                "%s: aggregated multiple epochs to one per-sample score for %d of %d "
                "samples (epoch_reduction=%r) before pairing",
                path,
                multi,
                len(per_sample),
                self.epoch_reduction,
            )
        scores: dict[object, float] = {}
        for sample_id, vals in per_sample.items():
            if self.epoch_reduction == "first":
                scores[sample_id] = vals[0]
            else:
                scores[sample_id] = sum(vals) / len(vals)
        return scores

    def _read_log(self, path: Path) -> dict:
        if path.suffix == ".eval" or zipfile.is_zipfile(path):
            with zipfile.ZipFile(path) as zf:
                # Inspect .eval archives keep the log body split across
                # header + samples entries; prefer a single JSON if present.
                names = [n for n in zf.namelist() if n.endswith(".json")]
                if "header.json" in names and any(n.startswith("samples/") for n in names):
                    with zf.open("header.json") as fh:
                        log = json.load(fh)
                    log["samples"] = []
                    for name in sorted(n for n in names if n.startswith("samples/")):
                        with zf.open(name) as fh:
                            log["samples"].append(json.load(fh))
                    return log
                if not names:
                    raise ValueError(f"{path}: no JSON entries in archive")
                with zf.open(names[0]) as fh:
                    return json.load(fh)
        return json.loads(path.read_text())
