"""High-level report API + framework adapters (end to end on synthetic files)."""

import csv
import json
import zipfile

import numpy as np
import pytest

from deltagate import evaluate_comparison, reliability_report
from deltagate.adapters import (
    InspectLogAdapter,
    LMEvalHarnessAdapter,
    RawScoresAdapter,
    ScoresAdapter,
    compare_runs,
)


def _runs(n=600, delta=0.05, noise=0.1, seed=0):
    rng = np.random.default_rng(seed)
    difficulty = rng.normal(0.6, 0.2, n)  # shared per-sample difficulty
    b = difficulty + rng.normal(0, noise, n)
    a = difficulty + delta + rng.normal(0, noise, n)
    return a, b


def test_real_delta_is_real():
    a, b = _runs(delta=0.05)
    report = evaluate_comparison(a, b, name="real", n_boot=1500)
    assert report.significant
    assert report.verdict().startswith("REAL")
    assert report.bootstrap["lower"] > 0
    assert "REAL" in report.render()


def test_zero_delta_is_noise_or_unresolved():
    a, b = _runs(delta=0.0, seed=1)
    report = evaluate_comparison(a, b, name="null", n_boot=1500)
    assert not report.significant
    assert "REAL" not in report.verdict()


def test_underpowered_verdict_mentions_min_detectable():
    a, b = _runs(n=40, delta=0.01, noise=0.3, seed=2)
    report = evaluate_comparison(a, b, name="tiny", n_boot=800)
    assert not report.significant
    assert report.underpowered
    assert "minimum detectable" in report.verdict()


def test_mapping_inputs_align_by_id():
    a, b = _runs(n=100, delta=0.08, seed=3)
    ids = [f"s{i}" for i in range(100)]
    map_a = dict(zip(ids, a, strict=True))
    map_b = dict(zip(reversed(ids), b[::-1], strict=True))  # same pairs, different ordering
    r_map = evaluate_comparison(map_a, map_b, n_boot=500)
    r_seq = evaluate_comparison(a, b, n_boot=500)
    assert r_map.delta == pytest.approx(r_seq.delta)
    with pytest.raises(TypeError):
        evaluate_comparison(map_a, list(b))


def test_identical_runs_flagged_invalid():
    a, _ = _runs(n=50)
    report = evaluate_comparison(a, a.copy(), n_boot=300)
    assert report.verdict().startswith("INVALID")


def test_n_trials_deflation_gates_marginal_delta():
    rng = np.random.default_rng(7)
    base = rng.normal(0.6, 0.2, 700)
    a = base + 0.012 + rng.normal(0, 0.14, 700)  # naive-significant-ish marginal delta
    naive = evaluate_comparison(a, base, n_boot=800, n_trials=1)
    trials = list(rng.normal(0.0, 0.12, 40))
    deflated = evaluate_comparison(a, base, n_boot=800, n_trials=40, trial_deltas=trials)
    if naive.significant:  # the marginal delta passes a single test...
        assert not deflated.significant  # ...but not best-of-40 selection


def test_suite_multiplicity_naive_vs_corrected():
    suite = {}
    for i in range(12):
        delta = 0.06 if i < 2 else 0.0  # 2 real effects, 10 nulls
        a, b = _runs(n=500, delta=delta, seed=100 + i)
        suite[f"task{i:02d}"] = (a, b)
    sr = reliability_report(suite, n_boot=400)
    assert set(sr.holm_survivors) >= {"task00", "task01"}
    assert set(sr.bh_survivors) >= set(sr.holm_survivors)  # FDR less conservative
    # The nulls overwhelmingly do not survive correction.
    assert len(sr.holm_survivors) <= 4
    out = sr.render()
    assert "survive Holm" in out and "task00" in out


# --- adapters -----------------------------------------------------------------


def test_raw_csv_and_json(tmp_path):
    adapter = RawScoresAdapter()
    assert isinstance(adapter, ScoresAdapter)

    csv_path = tmp_path / "a.csv"
    with csv_path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["id", "score"])
        w.writeheader()
        w.writerows([{"id": "s1", "score": "1"}, {"id": "s2", "score": "0.5"}])
    assert adapter.load(csv_path) == {"s1": 1.0, "s2": 0.5}

    obj_path = tmp_path / "b.json"
    obj_path.write_text(json.dumps({"s1": 0, "s2": 1}))
    assert adapter.load(obj_path) == {"s1": 0.0, "s2": 1.0}

    list_path = tmp_path / "c.json"
    list_path.write_text(json.dumps([{"id": "s1", "score": 1}, {"id": "s1", "score": 0}]))
    with pytest.raises(ValueError):  # duplicate ids must raise, not overwrite
        adapter.load(list_path)


def test_inspect_log_adapter_json_and_eval_zip(tmp_path):
    log = {
        "samples": [
            {"id": "q1", "epoch": 1, "scores": {"match": {"value": "C"}}},
            {"id": "q2", "epoch": 1, "scores": {"match": {"value": "I"}}},
            {"id": "q3", "epoch": 1, "scores": {"match": {"value": "P"}}},
        ]
    }
    json_path = tmp_path / "log.json"
    json_path.write_text(json.dumps(log))
    scores = InspectLogAdapter().load(json_path)
    assert scores == {"q1": 1.0, "q2": 0.0, "q3": 0.5}

    eval_path = tmp_path / "log.eval"
    with zipfile.ZipFile(eval_path, "w") as zf:
        zf.writestr("header.json", json.dumps({"eval": {"task": "demo"}}))
        for i, sample in enumerate(log["samples"]):
            zf.writestr(f"samples/{i}.json", json.dumps(sample))
    assert InspectLogAdapter(scorer="match").load(eval_path) == scores

    with pytest.raises(KeyError):
        InspectLogAdapter(scorer="nope").load(json_path)


def test_inspect_adapter_aggregates_epochs_to_one_per_sample(tmp_path):
    # Two epochs per sample must collapse to ONE per-sample score (mean) before
    # pairing — not be treated as independent pseudo-samples. Regression for the
    # multi-epoch paired-SE leak (ipfloater point 1).
    log = {
        "samples": [
            {"id": "q1", "epoch": 1, "scores": {"m": {"value": "C"}}},
            {"id": "q1", "epoch": 2, "scores": {"m": {"value": "I"}}},  # q1 -> mean 0.5
            {"id": "q2", "epoch": 1, "scores": {"m": {"value": "C"}}},
            {"id": "q2", "epoch": 2, "scores": {"m": {"value": "C"}}},  # q2 -> mean 1.0
        ]
    }
    path = tmp_path / "log.json"
    path.write_text(json.dumps(log))

    scores = InspectLogAdapter(scorer="m").load(path)
    assert scores == {"q1": 0.5, "q2": 1.0}  # one key per sample, epoch-averaged
    assert all(not isinstance(k, tuple) for k in scores)  # no (id, epoch) pseudo-samples

    # "first" reduction keeps the first epoch instead of averaging.
    first = InspectLogAdapter(scorer="m", epoch_reduction="first").load(path)
    assert first == {"q1": 1.0, "q2": 1.0}

    # A genuine duplicate (same id AND epoch) is still an error.
    dup = {
        "samples": [
            {"id": "q1", "epoch": 1, "scores": {"m": {"value": "C"}}},
            {"id": "q1", "epoch": 1, "scores": {"m": {"value": "I"}}},
        ]
    }
    dup_path = tmp_path / "dup.json"
    dup_path.write_text(json.dumps(dup))
    with pytest.raises(ValueError):
        InspectLogAdapter(scorer="m").load(dup_path)

    with pytest.raises(ValueError):
        InspectLogAdapter(epoch_reduction="median")


def test_lm_eval_harness_adapter_and_compare_runs(tmp_path):
    rng = np.random.default_rng(5)
    paths = []
    for name, boost in (("a", 0.10), ("b", 0.0)):
        path = tmp_path / f"samples_demo_{name}.jsonl"
        with path.open("w") as fh:
            for doc_id in range(400):
                acc = float(rng.random() < 0.6 + boost)
                fh.write(json.dumps({"doc_id": doc_id, "acc": acc, "target": "x"}) + "\n")
        paths.append(path)

    adapter = LMEvalHarnessAdapter(metric="acc")
    scores = adapter.load(paths[0])
    assert len(scores) == 400 and set(scores.values()) <= {0.0, 1.0}
    with pytest.raises(KeyError):
        LMEvalHarnessAdapter(metric="f1").load(paths[0])

    report = compare_runs(adapter, paths[0], paths[1], name="demo", n_boot=500)
    assert report.n == 400
    assert report.delta == pytest.approx(0.1, abs=0.08)


def test_verdict_warns_when_deflation_requested_but_impossible():
    # n_trials > 1 without trial deltas: the correction is NaN (no guessing),
    # and the verdict must NOT claim "survives best-of-N selection".
    a, b = _runs(delta=0.06, seed=21)
    report = evaluate_comparison(a, b, n_boot=500, n_trials=25)  # no trial_deltas
    assert not report.deflation_applied
    assert "survives" not in report.verdict()
    if report.significant:
        assert "UNCORRECTED for selection" in report.verdict()

    # With trial deltas supplied the correction is real and may claim survival.
    trials = list(np.random.default_rng(0).normal(0.0, 0.03, 25))
    corrected = evaluate_comparison(a, b, n_boot=500, n_trials=25, trial_deltas=trials)
    assert corrected.deflation_applied
    if corrected.significant:
        assert "survives best-of-25" in corrected.verdict()
