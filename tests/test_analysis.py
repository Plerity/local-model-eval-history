"""The analyses, checked against independent recomputation from the raw CSV files."""

from __future__ import annotations

from collections import defaultdict
import math

import pytest

from conftest import read_csv
from local_model_eval_history import analysis as an
from local_model_eval_history.data import load
from local_model_eval_history.report import render


def _csv_runs(data_dir):
    return read_csv(data_dir / "suite_runs.csv")


def test_model_table_matches_a_plain_recomputation(ds, data_dir):
    by_model = defaultdict(list)
    for r in _csv_runs(data_dir):
        if r["after_harness_fix"] == "1":
            by_model[r["model"]].append(r)
    rows = {m.model: m for m in an.model_rows(ds, after_fix=True)}
    assert set(rows) == set(by_model)
    for model, runs in by_model.items():
        ns = [(5 * float(r["quality"]) + 3 * float(r["tool_accuracy"])) / 8 for r in runs]
        assert rows[model].nospeed_mean == pytest.approx(sum(ns) / len(ns))
        assert rows[model].nospeed_min == pytest.approx(min(ns))
        assert rows[model].nospeed_max == pytest.approx(max(ns))
        assert len(rows[model].runs) == len(runs)


def test_model_table_is_sorted_best_first_and_sides_do_not_overlap(ds):
    post = an.model_rows(ds, after_fix=True)
    assert [m.nospeed_mean for m in post] == sorted((m.nospeed_mean for m in post), reverse=True)
    assert sum(len(m.runs) for m in post) + sum(len(m.runs) for m in an.model_rows(ds, after_fix=False)) == len(ds.suite_runs)


def test_timeouts_per_run_are_counted_from_task_rows(ds, data_dir):
    counts = defaultdict(int)
    for r in read_csv(data_dir / "suite_task_results.csv"):
        counts[r["run_id"]] += r["outcome"] == "timeout"
    for m in an.model_rows(ds, after_fix=True):
        assert m.timeouts_per_run == pytest.approx(sum(counts[r.run_id] for r in m.runs) / len(m.runs))


def test_category_table_matches_a_plain_recomputation(ds, data_dir):
    ct = an.category_table(ds)
    assert [m for m, _ in ct.rows] == [m.model for m in an.model_rows(ds, after_fix=True)]
    assert len(ct.prefixes) == 21 and sum(ct.sizes.values()) == 106
    tasks = {r["task_id"]: r for r in read_csv(data_dir / "suite_tasks.csv")}
    runs = {r["run_id"]: r for r in _csv_runs(data_dir) if r["after_harness_fix"] == "1" and r["model"] == "gpt-oss:120b"}
    cells = [r for r in read_csv(data_dir / "suite_task_results.csv") if r["run_id"] in runs]
    row = dict(ct.rows)["gpt-oss:120b"]
    for i, p in enumerate(ct.prefixes):
        q = [float(r["quality"]) for r in cells if tasks[r["task_id"]]["category"] == ct.names[p]]
        assert row[i] == pytest.approx(sum(q) / len(q))


def test_run_series_lists_repeated_models_oldest_first(ds):
    for model, points in an.run_series(ds):
        assert len(points) >= 5
        assert [d for d, _ in points] == sorted(d for d, _ in points)


def test_noise_uses_only_models_with_repeats_and_flags_the_leader(ds):
    n = an.noise(ds)
    rows = {r.model: r for r in n.rows}
    assert rows[n.leader].indistinguishable and rows[n.leader].z is None
    assert n.models_used == sum(1 for m in an.model_rows(ds, after_fix=True) if len(m.runs) >= 2)
    assert n.pooled_sd > 0
    # an obviously worse model is never called the same as the leader
    assert not rows["deepseek-r1:70b"].indistinguishable
    assert all(r.z is not None and r.z <= 0 or r.model == n.leader for r in n.rows)


def test_noise_is_repeatable(ds):
    assert an.noise(ds) == an.noise(ds)


def test_core_view_drops_exactly_the_listed_tasks(ds):
    core = an.core_check(ds)
    assert core.core_tasks == 106 - len(an.CORE_EXCLUDED)
    assert -1.0 <= core.spearman <= 1.0
    assert set(an.CORE_EXCLUDED) <= {t.task_id for t in ds.suite_tasks}


def test_core_excluded_matches_what_the_data_shows(ds):
    """The excluded list is not arbitrary: it is the defect notes plus what the records show."""
    noted = {t.task_id for t in ds.suite_tasks if any(not n.startswith("prompt_truncated") for n in t.harness_notes)}
    found = {d.task_id for d in an.never_full_credit(ds)} | {d.task_id for d in an.constant_zero_tool_accuracy(ds)}
    assert set(an.CORE_EXCLUDED) == noted | found


def test_never_full_credit_and_constant_zero_lists(ds):
    assert {d.task_id for d in an.never_full_credit(ds)} == {"cr-01", "ct-01"}
    assert {d.task_id for d in an.constant_zero_tool_accuracy(ds)} == {"bsr-01", "ct-04"}


def test_outcome_counts_add_up(ds):
    oc = {o.label: o for o in an.outcomes_by_difficulty(ds)}
    assert oc["all"].results == len(ds.suite_results)
    for o in oc.values():
        assert o.ok + o.timeout + o.error + o.ungrounded == o.results
    assert oc["easy"].results + oc["medium"].results + oc["hard"].results == oc["all"].results


def test_criterion_change_buckets_cover_every_run(ds):
    buckets = an.criterion_change(ds, "cr-03", "2026-11-02")
    assert sum(b.runs for b in buckets) == len(ds.suite_runs)
    by = {b.label: b for b in buckets}
    assert by["before"].full_credit == 0  # no run before the change earned full credit
    assert by["after"].full_credit > 0


def test_coupling_counts_pairs(ds):
    c = an.coupling(ds)
    post = sum(1 for r in ds.suite_runs if r.after_harness_fix)
    dependent = sum(1 for t in ds.suite_tasks if t.depends_on_task)
    assert c.pairs == post * dependent == c.writer_full + c.writer_not_full


def test_every_cited_decision_figure_is_recomputed_and_the_mismatch_is_reported(ds):
    out = {d.decision_id: an.recompute_decision(ds, d) for d in ds.routing_decisions}
    assert all(c.match for c in out["D1"]) and len(out["D1"]) == 2
    assert all(c.match for c in out["D2"]) and len(out["D2"]) == 5
    assert [c.match for c in out["D3"]] == [None]  # the decision states no count; the tables show one
    assert out["D3"][0].recomputed == "3" and out["D3"][0].recorded == "no count stated"


def test_decision_with_unknown_metric_raises(ds):
    from dataclasses import replace

    with pytest.raises(ValueError):
        an.recompute_decision(ds, replace(ds.routing_decisions[0], cited_metric="invented"))


def test_category_comparison_reproduces_the_recorded_claim(ds):
    d1 = ds.routing_decisions[0]
    n, a, b, below = an.category_comparison(ds, d1.cited_runs[0], d1.cited_runs[1])
    assert n == 95
    assert [g.category for g in below] == ["qa_quick"]
    assert a > b


def test_flaky_task_counts_partition_the_tasks(ds):
    d2 = next(d for d in ds.routing_decisions if d.decision_id == "D2")
    runs = [r for r in d2.cited_runs if r.startswith("qwen3-coder")]
    assert sum(an.flaky_tasks(ds, runs)) == 106


# == repository tasks ==


def test_holdout_first_attempt_counts_match_the_csv(ds, data_dir):
    rows = read_csv(data_dir / "repo_task_runs.csv")
    for h in an.holdout_rows(ds):
        every = [r for r in rows if r["split"] == "holdout" and r["model"] == h.model]
        started = sorted((r for r in every if r["error_class"] != "sandbox_setup"), key=lambda r: (r["ran_at_utc"], int(r["attempt"])))
        first = {}
        for r in started:  # a run that never started the task is not an attempt, so the next run is the first
            first.setdefault(r["task_id"], r)
        tasks = {r["task_id"] for r in every}
        assert h.tasks == len(tasks) and h.scored == len(first)
        assert h.passed == sum(r["passed"] == "1" and r["vacuous"] == "0" for r in first.values())
        assert h.errored == len(tasks) - len(first)
        if first:
            assert h.lo <= h.passed / h.scored <= h.hi


def test_pairs_use_only_common_scored_tasks(ds):
    for p in an.holdout_pairs(ds):
        assert p.only_a + p.only_b <= p.common <= 60
        assert 0.0 <= p.p <= 1.0


def _repo_row(model, split, task, *, when, attempt=1, passed=False, error_class="none"):
    status = "error" if error_class == "sandbox_setup" else ("completed" if passed else "failed")
    return {
        "ran_at_utc": when, "model": model, "split": split, "task_id": task, "task_class": "single_file_fix",
        "source": "unrecorded", "attempt": str(attempt), "status": status, "passed": "1" if passed else "0",
        "vacuous": "0", "error_class": error_class, "wall_budget_s": "", "duration_s": "100.0", "verifier_rc": "",
    }


def _with_repo_runs(data_copy, rows):
    """Replace the repository-task table with a synthetic one (manifest regenerated), so these tests do not depend on
    which runs happen to be recorded."""
    path = data_copy / "repo_task_runs.csv"
    header = path.read_text(encoding="utf-8").splitlines()[0]
    keep = header.split(",")
    lines = [header] + [",".join(r[k] for k in keep) for r in rows]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    from conftest import rewrite_manifest

    rewrite_manifest(data_copy)
    return load(data_copy)


def test_teacher_slot_is_empty_while_every_holdout_run_errored(data_copy):
    tasks = [f"rt_{i:012x}" for i in range(6)]
    rows = [_repo_row("qwen3.8:27b", "holdout", t, when="2026-12-16T11:00:00Z", attempt=a, error_class="sandbox_setup") for t in tasks for a in (1, 2)]
    ds = _with_repo_runs(data_copy, rows)
    (t,) = an.holdout_rows(ds)
    assert (t.tasks, t.scored, t.passed, t.errored) == (6, 0, 0, 6)
    assert t.lo is None
    text = " ".join(render(ds, "repo").split())
    assert "all 6 tasks have only runs that errored at sandbox setup; none is scored" in text
    assert "no scored run" in text


def test_a_later_scored_run_fills_the_slot_and_errors_are_not_failures(data_copy):
    tasks = [f"rt_{i:012x}" for i in range(10)]
    rows = [_repo_row("qwen3.8:27b", "holdout", t, when="2026-12-16T11:00:00Z", error_class="sandbox_setup") for t in tasks]
    # a re-run after the sandbox fix: the first 6 tasks run, 4 of them pass; the last 4 tasks still have only errors
    rows += [_repo_row("qwen3.8:27b", "holdout", t, when="2026-12-19T09:00:00Z", attempt=1, passed=i < 4) for i, t in enumerate(tasks[:6])]
    ds = _with_repo_runs(data_copy, rows)
    (t,) = an.holdout_rows(ds)
    assert (t.tasks, t.scored, t.passed, t.errored) == (10, 6, 4, 4)
    assert t.lo < 4 / 6 < t.hi
    assert t.newest_run == "2026-12-19T09:00:00Z"
    assert "Teacher arm: 6 of 10 tasks scored on a first attempt; 4 tasks have only runs that errored" in " ".join(render(ds, "repo").split())


def test_a_partly_scored_teacher_is_paired_with_the_others_on_its_own_tasks(data_copy):
    tasks = [f"rt_{i:012x}" for i in range(8)]
    rows = []
    for i, t in enumerate(tasks):  # base solves the first two tasks only
        rows.append(_repo_row("qwen3:8b", "holdout", t, when="2026-11-07T10:00:00Z", passed=i < 2))
    for i, t in enumerate(tasks[:4]):  # the teacher was scored on four tasks and solves three of them
        rows.append(_repo_row("qwen3.8:27b", "holdout", t, when="2026-12-18T10:00:00Z", passed=i != 0))
    for t in tasks[4:]:
        rows.append(_repo_row("qwen3.8:27b", "holdout", t, when="2026-12-16T10:00:00Z", error_class="sandbox_setup"))
    ds = _with_repo_runs(data_copy, rows)
    pair = next(p for p in an.holdout_pairs(ds) if p.a == "qwen3:8b" and p.b == "qwen3.8:27b")
    # on the four common tasks: base solved tasks 0 and 1, teacher solved 1, 2 and 3 -> only base: task 0; only teacher: 2, 3
    assert (pair.common, pair.only_a, pair.only_b) == (4, 1, 2)
    teacher = next(h for h in an.holdout_rows(ds) if h.role == "teacher")
    assert (teacher.tasks, teacher.scored, teacher.passed, teacher.errored) == (8, 4, 3, 4)


def test_a_fully_scored_teacher_after_an_errored_pass_reads_as_complete(data_copy):
    tasks = [f"rt_{i:012x}" for i in range(5)]
    rows = [_repo_row("qwen3.8:27b", "holdout", t, when="2026-12-16T11:00:00Z", error_class="sandbox_setup") for t in tasks]
    rows += [_repo_row("qwen3.8:27b", "holdout", t, when="2026-12-18T21:00:00Z", passed=i < 4) for i, t in enumerate(tasks)]
    ds = _with_repo_runs(data_copy, rows)
    (t,) = an.holdout_rows(ds)
    assert (t.tasks, t.scored, t.passed, t.errored) == (5, 5, 4, 0)
    assert "all 5 tasks scored on a first attempt" in " ".join(render(ds, "repo").split())


def test_first_attempt_is_the_earliest_scored_run_not_a_retry(data_copy):
    t = "rt_000000000001"
    rows = [
        _repo_row("qwen3:8b", "holdout", t, when="2026-11-07T10:00:00Z", passed=False),
        _repo_row("qwen3:8b", "holdout", t, when="2026-11-07T11:00:00Z", attempt=2, passed=True),
    ]
    (h,) = an.holdout_rows(_with_repo_runs(data_copy, rows))
    assert (h.scored, h.passed) == (1, 0)


def test_pool_tables_cover_every_scored_task(ds):
    by_class, by_source = an.teacher_pool(ds)
    assert sum(r.tasks for r in by_class) == sum(r.tasks for r in by_source)
    for r in by_class + by_source:
        assert r.lo <= r.passed / r.tasks <= r.hi


# == needle recall, weekly recall ==


def test_niah_rows_agree_with_the_run_table(ds):
    for r in an.niah_rows(ds):
        assert r.single_found / r.run.single_probes == pytest.approx(r.run.single_recall, abs=1e-3)
        assert r.single_found + r.single_wrong + r.single_budget_out + r.single_other == r.run.single_probes
        assert r.lo <= r.single_found / r.run.single_probes <= r.hi


def test_niah_depth_grid_has_ten_depths_of_three_trials(ds):
    for r in ds.niah_runs:
        grid = an.niah_depth_grid(ds, r.run_id)
        assert len(grid) == 10 and all(tried == 3 for _, tried in grid.values())


def test_cache_comparison_pairs_f16_with_q8(ds):
    comps = an.niah_cache_comparison(ds)
    assert {(c.model, c.num_ctx) for c in comps} == {("gpt-oss:120b", 32768), ("gpt-oss:120b", 65536), ("gpt-oss:120b", 131072)}
    assert all(0 <= c.p <= 1 for c in comps)


def test_rag_outlier_is_the_lowest_model_row(ds):
    out = an.rag_outlier(ds)
    assert out.value == min(r.nugget_recall for r in ds.rag if r.generator != "extractive")
    assert out.robust_z < -3
    assert math.isfinite(out.robust_z)


def test_rag_epochs_are_ordered_changes_of_the_fingerprint(ds):
    seen = []
    for r in ds.rag:
        if r.corpus_fingerprint not in seen:
            seen.append(r.corpus_fingerprint)
        assert r.corpus_epoch == seen.index(r.corpus_fingerprint) + 1
    assert [e[0] for e in an.rag_epoch_summary(ds)] == [1, 2, 3]
