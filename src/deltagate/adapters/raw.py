"""Generic raw-scores adapter: CSV or JSON per-sample scores.

Accepted shapes:

* **CSV** with an id column and a score column (defaults ``id`` / ``score``).
* **JSON** as either a ``{sample_id: score}`` object, or a list of
  ``{"id": ..., "score": ...}`` records (key names configurable).

Use this when your harness isn't directly supported — any eval that can dump
two columns can be gated.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

__all__ = ["RawScoresAdapter"]


class RawScoresAdapter:
    """Adapter for plain CSV/JSON per-sample score files."""

    def __init__(self, id_key: str = "id", score_key: str = "score") -> None:
        self.id_key = id_key
        self.score_key = score_key

    def load(self, source: str | Path) -> dict[object, float]:
        """Load ``{sample_id: score}`` from a ``.csv`` or ``.json`` file."""
        path = Path(source)
        if path.suffix.lower() == ".csv":
            return self._load_csv(path)
        if path.suffix.lower() == ".json":
            return self._load_json(path)
        raise ValueError(f"unsupported raw-scores file type: {path.suffix!r} ({path})")

    def _load_csv(self, path: Path) -> dict[object, float]:
        scores: dict[object, float] = {}
        with path.open(newline="") as fh:
            reader = csv.DictReader(fh)
            if (
                reader.fieldnames is None
                or self.id_key not in reader.fieldnames
                or self.score_key not in reader.fieldnames
            ):
                raise ValueError(
                    f"{path}: CSV must have {self.id_key!r} and {self.score_key!r} "
                    f"columns (found {reader.fieldnames})"
                )
            for row in reader:
                self._put(scores, row[self.id_key], row[self.score_key], path)
        if not scores:
            raise ValueError(f"{path}: no score rows found")
        return scores

    def _load_json(self, path: Path) -> dict[object, float]:
        data = json.loads(path.read_text())
        scores: dict[object, float] = {}
        if isinstance(data, dict):
            for key, value in data.items():
                self._put(scores, key, value, path)
        elif isinstance(data, list):
            for record in data:
                if (
                    not isinstance(record, dict)
                    or self.id_key not in record
                    or self.score_key not in record
                ):
                    raise ValueError(
                        f"{path}: list records must have {self.id_key!r} and "
                        f"{self.score_key!r} keys (got {record!r})"
                    )
                self._put(scores, record[self.id_key], record[self.score_key], path)
        else:
            raise ValueError(f"{path}: expected a JSON object or list of records")
        if not scores:
            raise ValueError(f"{path}: no score entries found")
        return scores

    def _put(self, scores: dict[object, float], key: object, value: object, path: Path) -> None:
        if key in scores:
            raise ValueError(f"{path}: duplicate sample id {key!r}")
        scores[key] = float(value)  # type: ignore[arg-type]
