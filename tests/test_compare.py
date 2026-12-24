import json

import pytest

from trialx.compare import CompareError, compare, load_run, main

LABELS = {
    "study_type": "INTERVENTIONAL",
    "intervention_types": ["DEVICE"],
    "interventions": ["Deep Brain Stimulation"],
    "conditions": ["Parkinson Disease"],
}
PERFECT = json.dumps(LABELS)
MISSES_CONDITION = json.dumps({**LABELS, "conditions": []})


def write_run(path, run_name, outputs_by_id, data_sha256="abc123"):
    details = {
        "metrics": {"run_name": run_name},
        "run": {"data_sha256": data_sha256},
        "outputs": [{"nct_id": nct_id, "output": output, "labels": LABELS}
                    for nct_id, output in outputs_by_id.items()],
    }
    path.write_text(json.dumps(details), encoding="utf-8")
    return str(path)


def metric_row(result, metric_name):
    return next(row for row in result["metrics"] if row["metric"] == metric_name)


def ids(count):
    return [f"NCT{index:08d}" for index in range(count)]


def test_identical_runs_have_zero_difference(tmp_path):
    outputs = dict.fromkeys(ids(20), PERFECT)
    run_a = load_run(write_run(tmp_path / "a.json", "a", outputs))
    run_b = load_run(write_run(tmp_path / "b.json", "b", outputs))
    result = compare(run_a, run_b, resamples=200)
    for row in result["metrics"]:
        assert row["difference"] == 0
        assert row["low"] == 0 and row["high"] == 0
    assert result["regressions"] == [] and result["improvements"] == []


def test_consistent_drop_has_interval_below_zero(tmp_path):
    run_a = load_run(write_run(tmp_path / "a.json", "fp16", dict.fromkeys(ids(30), PERFECT)))
    run_b = load_run(write_run(tmp_path / "b.json", "q4", dict.fromkeys(ids(30), MISSES_CONDITION)))
    result = compare(run_a, run_b, resamples=200)
    conditions = metric_row(result, "conditions_f1")
    assert conditions["a"] == 1.0 and conditions["b"] == 0.0
    assert conditions["high"] < 0
    assert len(result["regressions"]) == 30
    assert result["regressions"][0]["worse_fields"] == ["conditions"]


def test_noisy_small_difference_interval_includes_zero(tmp_path):
    # One example out of 30 differs: too little evidence to call it a real gap.
    outputs_a = dict.fromkeys(ids(30), PERFECT)
    outputs_b = {**outputs_a, ids(30)[0]: MISSES_CONDITION}
    result = compare(load_run(write_run(tmp_path / "a.json", "a", outputs_a)),
                     load_run(write_run(tmp_path / "b.json", "b", outputs_b)), resamples=500)
    conditions = metric_row(result, "conditions_f1")
    assert conditions["difference"] < 0
    assert conditions["low"] < 0 <= conditions["high"]


def test_examples_are_paired_by_id_not_by_position(tmp_path):
    outputs_a = {"NCT00000001": PERFECT, "NCT00000002": MISSES_CONDITION}
    outputs_b = {"NCT00000002": MISSES_CONDITION, "NCT00000001": PERFECT}  # same answers, other order
    result = compare(load_run(write_run(tmp_path / "a.json", "a", outputs_a)),
                     load_run(write_run(tmp_path / "b.json", "b", outputs_b)), resamples=50)
    assert result["regressions"] == [] and result["improvements"] == []


def test_same_seed_gives_same_interval(tmp_path):
    outputs_a = dict.fromkeys(ids(25), PERFECT)
    outputs_b = {**outputs_a, ids(25)[0]: MISSES_CONDITION, ids(25)[1]: "not json"}
    run_a = load_run(write_run(tmp_path / "a.json", "a", outputs_a))
    run_b = load_run(write_run(tmp_path / "b.json", "b", outputs_b))
    assert compare(run_a, run_b, resamples=100, seed=7) == compare(run_a, run_b, resamples=100, seed=7)


def test_different_test_files_are_rejected(tmp_path):
    run_a = load_run(write_run(tmp_path / "a.json", "a", dict.fromkeys(ids(3), PERFECT), data_sha256="one"))
    run_b = load_run(write_run(tmp_path / "b.json", "b", dict.fromkeys(ids(3), PERFECT), data_sha256="two"))
    with pytest.raises(CompareError, match="different test files"):
        compare(run_a, run_b)


def test_different_example_sets_are_rejected(tmp_path):
    run_a = load_run(write_run(tmp_path / "a.json", "a", dict.fromkeys(ids(5), PERFECT)))
    run_b = load_run(write_run(tmp_path / "b.json", "b", dict.fromkeys(ids(3), PERFECT)))
    with pytest.raises(CompareError, match="2 only in a, 0 only in b"):
        compare(run_a, run_b)


def test_duplicate_ids_are_rejected(tmp_path):
    path = tmp_path / "a.json"
    path.write_text(json.dumps({"outputs": [{"nct_id": "NCT1", "output": "", "labels": LABELS}] * 2}))
    with pytest.raises(CompareError, match="more than once"):
        load_run(str(path))


def test_old_outputs_are_rescored_with_current_parser(tmp_path):
    # The old first-{-to-last-} slice scored this reply as invalid JSON.
    trailing_note = PERFECT + " (copied {verbatim})"
    run_a = load_run(write_run(tmp_path / "a.json", "a", {"NCT00000001": PERFECT}))
    run_b = load_run(write_run(tmp_path / "b.json", "b", {"NCT00000001": trailing_note}))
    assert metric_row(compare(run_a, run_b, resamples=10), "valid_json_rate")["b"] == 1.0


def test_main_writes_markdown_report(tmp_path, capsys):
    path_a = write_run(tmp_path / "a.json", "fp16", dict.fromkeys(ids(10), PERFECT))
    path_b = write_run(tmp_path / "b.json", "q4", dict.fromkeys(ids(10), MISSES_CONDITION))
    out_path = tmp_path / "report.md"
    main([path_a, path_b, "--resamples", "50", "--out", str(out_path)])
    report = out_path.read_text(encoding="utf-8")
    assert report.startswith("# q4 vs fp16")
    assert "| conditions_f1 | 1.000 | 0.000 | -1.000 |" in report
    assert "10 examples scored lower in q4, 0 scored higher." in report
    assert capsys.readouterr().out == report


def test_main_rejects_missing_file(tmp_path):
    with pytest.raises(SystemExit):
        main([str(tmp_path / "missing.json"), str(tmp_path / "also_missing.json")])
