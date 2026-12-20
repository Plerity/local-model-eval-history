import csv
import hashlib
import json
from pathlib import Path

import pytest

from conftest import append_rows, read_csv, rewrite_manifest
from local_model_eval_history.data import SCHEMAS, DataError, check_dataset, find_data_dir, load


def test_shipped_tables_load_and_cross_check(ds):
    assert check_dataset(ds) == []
    assert set(ds.manifest["files"]) == set(SCHEMAS)


def test_every_hash_in_the_manifest_matches_the_file(data_dir):
    manifest = json.loads((data_dir / "MANIFEST.json").read_text(encoding="utf-8"))
    for name, entry in manifest["files"].items():
        assert "sha256:" + hashlib.sha256((data_dir / name).read_bytes()).hexdigest() == entry["sha256"], name


def test_no_unlisted_file_sits_in_data(data_dir):
    names = {p.name for p in data_dir.iterdir()}
    assert names == set(SCHEMAS) | {"MANIFEST.json", "SCHEMA.md"}


def test_suite_shape(ds):
    assert len(ds.suite_tasks) == 106
    assert len(ds.suite_runs) == 86
    assert len(ds.suite_results) == 86 * 106
    per_run = ds.results_by_run()
    assert all(len(v) == 106 for v in per_run.values())
    assert all(run.tasks == 106 for run in ds.suite_runs)


def test_run_ids_name_a_model_and_a_start_minute(ds):
    for run in ds.suite_runs:
        assert run.run_id == f"{run.model}|{run.started_local[:16]}"


def test_harness_fix_flag_matches_the_date(ds):
    for run in ds.suite_runs:
        assert run.after_harness_fix == (run.started_local[:16] >= "2026-10-19T06:10")


def test_completed_count_equals_ok_rows(ds):
    by_run = ds.results_by_run()
    for run in ds.suite_runs:
        assert run.completed == sum(1 for r in by_run[run.run_id].values() if r.outcome == "ok")


def test_recorded_aggregates_are_reproduced_by_independent_code(data_dir):
    """Recompute each run's recorded quality, tool accuracy, speed and composite from the task rows, without the
    package's own aggregation code."""
    runs = {r["run_id"]: r for r in read_csv(data_dir / "suite_runs.csv")}
    rows: dict[str, list[dict[str, str]]] = {}
    for r in read_csv(data_dir / "suite_task_results.csv"):
        rows.setdefault(r["run_id"], []).append(r)
    for rid, rs in rows.items():
        comp = lambda r: 0.5 * float(r["quality"]) + 0.2 * float(r["speed"]) + 0.3 * float(r["tool_accuracy"])  # noqa: E731
        kept = sorted(rs, key=lambda r: (comp(r), r["task_id"]))[1:-1]
        q = sum(float(r["quality"]) for r in kept) / len(kept)
        t = sum(float(r["tool_accuracy"]) for r in kept) / len(kept)
        speeds = sorted(float(r["speed"]) for r in kept)[(len(kept) + 7) // 8 :]
        s = sum(speeds) / len(speeds)
        c = 0.5 * q + 0.2 * s + 0.3 * t
        rec = runs[rid]
        assert abs(q - float(rec["quality"])) <= 0.06, rid
        assert abs(t - float(rec["tool_accuracy"])) <= 0.06, rid
        assert abs(s - float(rec["speed"])) <= 0.06, rid
        assert abs(c - float(rec["composite"])) <= 0.06, rid


def test_repository_task_rows_stop_at_the_recorded_cutoff(ds):
    cutoff = ds.manifest["extracted_through"]
    assert cutoff.endswith("Z")
    assert max(r.ran_at_utc for r in ds.repo_runs) <= cutoff


def test_disjointness_result_the_readme_quotes_is_in_the_manifest(ds):
    checks = ds.manifest["repo_task_checks"]
    assert checks["holdout_tasks"] == 60 and checks["holdout_and_pool_overlap"] == 0
    assert checks["training_task_lists_checked"] == 3 and checks["training_task_lists_inside_pool"] is True
    assert checks["training_task_lists_touching_holdout"] == 0
    held = {r.task_id for r in ds.repo_runs if r.split == "holdout"}
    pool = {r.task_id for r in ds.repo_runs if r.split == "pool"}
    assert len(held) == 60 and not held & pool


def test_base_arm_timeouts_record_a_600_second_budget(ds):
    """The README says the base arm's timeouts record a 600-second limit."""
    budgets = {r.wall_budget_s for r in ds.repo_runs if r.model == "qwen3:8b" and r.error_class == "timeout"}
    assert budgets == {600}


def test_an_ungrounded_retrieval_result_scores_zero_quality(ds):
    """The README says a retrieval task that retrieved nothing scores 0; the records agree."""
    rows = [r for r in ds.suite_results if r.outcome == "ungrounded"]
    assert rows and all(r.quality == 0.0 for r in rows)


def test_published_task_texts_are_exactly_the_reviewed_list(ds):
    published = {t.task_id for t in ds.suite_tasks if t.prompt}
    assert published == {"eh-01", "eh-02", "qa-02", "qa-03", "qa-04", "qa-05", "sh-01", "sh-05"}


def test_missing_data_directory_is_a_clean_error(tmp_path):
    with pytest.raises(DataError, match="data directory not found"):
        load(tmp_path)


def test_env_var_and_argument_choose_the_directory(monkeypatch, data_dir, tmp_path):
    monkeypatch.setenv("LOCAL_MODEL_EVAL_DATA", str(data_dir))
    assert find_data_dir() == data_dir
    assert find_data_dir(data_dir) == data_dir
    monkeypatch.setenv("LOCAL_MODEL_EVAL_DATA", str(tmp_path))
    with pytest.raises(DataError):
        find_data_dir()


def test_a_changed_cell_is_refused_by_the_hash(data_copy):
    path = data_copy / "suite_runs.csv"
    path.write_text(path.read_text(encoding="utf-8").replace("2026-10-23T13:36:23", "2026-10-23T13:36:24", 1), encoding="utf-8")
    with pytest.raises(DataError, match="hash"):
        load(data_copy)


def test_a_file_changed_with_a_regenerated_manifest_still_loads_but_cross_checks_catch_a_changed_score(data_copy):
    path = data_copy / "suite_task_results.csv"
    lines = path.read_text(encoding="utf-8").splitlines()
    cells = lines[1].split(",")
    cells[2] = "0.0" if cells[2] != "0.0" else "100.0"  # quality of the first row
    lines[1] = ",".join(cells)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    rewrite_manifest(data_copy)
    problems = check_dataset(load(data_copy))
    assert any("recorded" in p and "quality" in p for p in problems)


def test_a_missing_table_is_refused(data_copy):
    (data_copy / "rag_weekly.csv").unlink()
    with pytest.raises(DataError, match="cannot read rag_weekly.csv"):
        load(data_copy)


def test_a_changed_header_is_refused(data_copy):
    path = data_copy / "rag_weekly.csv"
    path.write_text(path.read_text(encoding="utf-8").replace("top_k", "topk", 1), encoding="utf-8")
    rewrite_manifest(data_copy)
    with pytest.raises(DataError, match="header"):
        load(data_copy)


def test_a_short_row_is_refused(data_copy):
    path = data_copy / "rag_weekly.csv"
    with path.open("a", encoding="utf-8") as fh:
        fh.write("2026-12-15T03:30,abc\n")
    rewrite_manifest(data_copy)
    with pytest.raises(DataError, match="cells"):
        load(data_copy)


def test_a_non_number_is_refused(data_copy):
    path = data_copy / "suite_runs.csv"
    path.write_text(path.read_text(encoding="utf-8").replace(",55.8,", ",fifty,", 1), encoding="utf-8")
    rewrite_manifest(data_copy)
    with pytest.raises(DataError, match="not a number"):
        load(data_copy)


def test_an_unknown_outcome_is_refused(data_copy):
    path = data_copy / "suite_task_results.csv"
    path.write_text(path.read_text(encoding="utf-8").replace(",timeout\n", ",gave_up\n", 1), encoding="utf-8")
    rewrite_manifest(data_copy)
    with pytest.raises(DataError, match="unknown outcome"):
        load(data_copy)


def test_a_row_count_that_disagrees_with_the_manifest_is_refused(data_copy):
    manifest = json.loads((data_copy / "MANIFEST.json").read_text(encoding="utf-8"))
    manifest["files"]["rag_weekly.csv"]["rows"] += 1
    (data_copy / "MANIFEST.json").write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(DataError, match="rows"):
        load(data_copy)


def test_a_broken_manifest_is_refused(data_copy):
    (data_copy / "MANIFEST.json").write_text("{not json", encoding="utf-8")
    with pytest.raises(DataError, match="MANIFEST"):
        load(data_copy)


def test_an_added_path_is_caught_by_the_cross_check(data_copy):
    path = data_copy / "niah_runs.csv"
    path.write_text(path.read_text(encoding="utf-8").replace("medium", "/ho" + "me/x/medium", 1), encoding="utf-8")
    rewrite_manifest(data_copy)
    assert any("path" in p for p in check_dataset(load(data_copy)))


@pytest.mark.parametrize(
    "entry",
    [
        '{"rows": 3}',  # no sha256
        '"a string"',
        '{"sha256": 5, "rows": 3}',  # sha256 not text
        '{"sha256": "sha256:x", "rows": "3"}',  # rows not a whole number
        '{"sha256": "sha256:x", "rows": true}',  # a bool is not a count
        "null",
    ],
)
def test_a_malformed_manifest_entry_is_a_data_error_not_a_traceback(data_copy, entry):
    import re

    path = data_copy / "MANIFEST.json"
    text = path.read_text(encoding="utf-8")
    path.write_text(re.sub(r'("rag_weekly.csv": )\{[^}]*\}', lambda m: m.group(1) + entry, text), encoding="utf-8")
    with pytest.raises(DataError, match="MANIFEST.json entry for rag_weekly.csv"):
        load(data_copy)


def _edit_repo_rows(data_copy, edit):
    """Rewrite repo_task_runs.csv through ``edit(list of row dicts)`` and regenerate the manifest."""
    rows = read_csv(data_copy / "repo_task_runs.csv")
    edit(rows)
    path = data_copy / "repo_task_runs.csv"
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    rewrite_manifest(data_copy)
    return check_dataset(load(data_copy))


def test_repo_rows_that_were_not_changed_pass_the_repository_checks(data_copy):
    assert _edit_repo_rows(data_copy, lambda rows: None) == []


@pytest.mark.parametrize(
    "column,value",
    [
        ("passed", "true"), ("passed", "2"), ("passed", ""), ("vacuous", "yes"), ("vacuous", "-1"),
        ("status", "done"), ("split", "train"), ("error_class", "boom"),
        ("duration_s", "nan"), ("duration_s", "inf"), ("duration_s", "-5"),
    ],
)
def test_a_value_outside_the_documented_vocabulary_is_a_data_error_at_load(data_copy, column, value):
    """A token other than the documented ones is refused, never read as 0, even with a regenerated manifest."""
    rows = read_csv(data_copy / "repo_task_runs.csv")
    next(r for r in rows if r["passed"] == "1")[column] = value
    path = data_copy / "repo_task_runs.csv"
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    rewrite_manifest(data_copy)
    with pytest.raises(DataError, match=rf"repo_task_runs.csv: column '{column}'"):
        load(data_copy)


def test_the_other_error_class_is_allowed_with_a_failed_or_errored_status(data_copy):
    def edit(rows):
        next(r for r in rows if r["status"] == "failed")["error_class"] = "other"
        next(r for r in rows if r["status"] == "error")["error_class"] = "other"

    assert _edit_repo_rows(data_copy, edit) == []


def test_other_is_not_allowed_with_a_completed_status(data_copy):
    def edit(rows):
        next(r for r in rows if r["status"] == "completed")["error_class"] = "other"

    assert any("status and error_class disagree" in p for p in _edit_repo_rows(data_copy, edit))


def test_a_manifest_entry_for_a_table_that_does_not_exist_is_reported_and_not_counted(data_copy, capsys):
    from local_model_eval_history.cli import main

    manifest = json.loads((data_copy / "MANIFEST.json").read_text(encoding="utf-8"))
    manifest["files"]["ghost.csv"] = {"sha256": "sha256:x", "rows": 1}
    (data_copy / "MANIFEST.json").write_text(json.dumps(manifest), encoding="utf-8")
    assert any("ghost.csv, which is not a table of this version" in p for p in check_dataset(load(data_copy)))
    code = main(["verify", "--data", str(data_copy)])
    err = capsys.readouterr().err
    assert code == 1 and f"{len(SCHEMAS)} files match" in err


def test_one_arm_missing_a_held_out_task_is_caught_even_when_the_union_is_complete(data_copy):
    def edit(rows):
        gone = next(r for r in rows if r["split"] == "holdout" and r["model"] == "qwen3:8b")["task_id"]
        rows[:] = [r for r in rows if not (r["model"] == "qwen3:8b" and r["task_id"] == gone)]

    problems = _edit_repo_rows(data_copy, edit)
    assert any("qwen3:8b has held-out runs on 59 tasks, expected 60" in p for p in problems)
    assert not any("held-out task ids, expected" in p for p in problems)  # the union of arms is still 60


def test_a_timeout_marked_as_passed_is_caught(data_copy):
    def edit(rows):
        t = next(r for r in rows if r["status"] == "timeout")
        t["passed"] = "1"

    problems = _edit_repo_rows(data_copy, edit)
    assert any("passed=1 without status completed" in p for p in problems)


def test_a_status_that_disagrees_with_its_error_class_is_caught(data_copy):
    def edit(rows):
        next(r for r in rows if r["status"] == "failed")["error_class"] = "timeout"

    assert any("status and error_class disagree" in p for p in _edit_repo_rows(data_copy, edit))


def test_vacuous_without_passed_is_caught(data_copy):
    def edit(rows):
        next(r for r in rows if r["passed"] == "0")["vacuous"] = "1"

    assert any("vacuous=1 without passed=1" in p for p in _edit_repo_rows(data_copy, edit))


def test_a_row_after_the_cutoff_is_caught(data_copy):
    def edit(rows):
        rows[-1]["ran_at_utc"] = "2026-12-19T00:00:00Z"

    assert any("after extracted_through" in p for p in _edit_repo_rows(data_copy, edit))


def test_a_missing_held_out_task_is_caught(data_copy):
    def edit(rows):
        gone = next(r["task_id"] for r in rows if r["split"] == "holdout")
        rows[:] = [r for r in rows if r["task_id"] != gone]

    assert any("held-out task ids, expected 60" in p for p in _edit_repo_rows(data_copy, edit))


def test_a_task_in_both_the_held_out_split_and_the_pool_is_caught(data_copy):
    def edit(rows):
        hold = next(r for r in rows if r["split"] == "holdout")
        pool = next(r for r in rows if r["split"] == "pool")
        pool["task_id"] = hold["task_id"]

    assert any("both the held-out split and the pool" in p for p in _edit_repo_rows(data_copy, edit))


def test_a_manifest_without_the_cutoff_is_caught(data_copy):
    manifest = json.loads((data_copy / "MANIFEST.json").read_text(encoding="utf-8"))
    del manifest["extracted_through"]
    (data_copy / "MANIFEST.json").write_text(json.dumps(manifest), encoding="utf-8")
    assert any("extracted_through is missing" in p for p in check_dataset(load(data_copy)))


def test_a_cited_run_that_does_not_exist_is_caught(data_copy):
    path = data_copy / "routing_decisions.csv"
    path.write_text(path.read_text(encoding="utf-8").replace("qwen3:32b|2026-10-18T22:44", "qwen3:32b|2026-10-18T22:45", 1), encoding="utf-8")
    rewrite_manifest(data_copy)
    assert any("D1" in p and "not in suite_runs" in p for p in check_dataset(load(data_copy)))


def test_a_duplicate_task_row_is_caught(data_copy):
    first = read_csv(data_copy / "suite_task_results.csv")[0]
    append_rows(data_copy, "suite_task_results.csv", [first])
    problems = check_dataset(load(data_copy))
    assert any("twice" in p or "cover" in p for p in problems)


def test_csv_files_are_plain_utf8_with_unix_newlines(data_dir):
    for name in SCHEMAS:
        raw = (data_dir / name).read_bytes()
        raw.decode("utf-8")
        assert b"\r" not in raw
        assert raw.endswith(b"\n")
        with (data_dir / name).open(encoding="utf-8", newline="") as fh:
            assert tuple(next(csv.reader(fh))) == SCHEMAS[name]
