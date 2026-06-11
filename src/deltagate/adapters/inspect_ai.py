"""Inspect AI log adapter: per-sample scores from an Inspect eval log.

Reads Inspect's JSON eval-log format (``--log-format json``, or a ``.eval``
zip archive, whose main entry is the same JSON document) and extracts
``{sample_id: score}`` for a chosen scorer. String score values are mapped the
same way Inspect's ``value_to_float()`` does: ``"C"`` (correct) -> 1.0,
``"I"`` (incorrect) -> 0.0, ``"P"`` (partial) -> 0.5, ``"N"`` (no answer) ->
0.0; numeric and boolean values are cast to float.

Pure stdlib — this adapter does not import ``inspect_ai``.
"""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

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

    def __init__(self, scorer: str | None = None) -> None:
        """``scorer`` picks which scorer's value to read when a sample has
        several; default (None) uses the first scorer on each sample."""
        self.scorer = scorer

    def load(self, source: str | Path) -> dict[object, float]:
        path = Path(source)
        log = self._read_log(path)
        samples = log.get("samples")
        if not samples:
            raise ValueError(f"{path}: no samples in log (was it written with samples?)")
        scores: dict[object, float] = {}
        for sample in samples:
            sample_id = sample.get("id")
            epoch = sample.get("epoch", 1)
            key = sample_id if epoch in (1, None) else (sample_id, epoch)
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
            if key in scores:
                raise ValueError(f"{path}: duplicate sample id {key!r}")
            scores[key] = _score_to_float(block.get("value"))
        if not scores:
            raise ValueError(f"{path}: no scored samples found")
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
