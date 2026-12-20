from __future__ import annotations

import re

import pytest

from conftest import ROOT, read_csv
from local_model_eval_history import report
from local_model_eval_history.report import SECTIONS, render, table


def test_table_aligns_and_pads():
    out = table(("name", "n"), [("a", 1), ("longer", 22)])
    assert out == "name     n\n------  --\na        1\nlonger  22"
    assert table(("a", "b"), [("x", "y")], left=2) == "a  b\n-  -\nx  y"


def test_table_with_no_rows_still_prints_headers():
    assert table(("a", "b"), []).splitlines()[0] == "a  b"


def test_every_section_renders_and_is_deterministic(ds):
    for s in SECTIONS:
        first = render(ds, s)
        assert first.strip() and first == render(ds, s)


def test_unknown_section_is_refused(ds):
    with pytest.raises(KeyError):
        render(ds, "nothing")


def test_all_is_every_section_in_order(ds):
    out = render(ds, "all")
    positions = [out.index(f"== {s} ==") for s in SECTIONS]
    assert positions == sorted(positions)


def test_report_text_is_ascii(ds):
    render(ds, "all").encode("ascii")


def test_the_lead_table_prints_the_stored_figures(ds, data_dir):
    """Each printed no-speed mean is the plain mean of the (5q + 3t)/8 of that model's post-fix runs, one decimal."""
    runs = [r for r in read_csv(data_dir / "suite_runs.csv") if r["after_harness_fix"] == "1"]
    text = render(ds, "suite")
    models = sorted({r["model"] for r in runs})
    for m in models:
        vals = [(5 * float(r["quality"]) + 3 * float(r["tool_accuracy"])) / 8 for r in runs if r["model"] == m]
        expected = f"{sum(vals) / len(vals):.1f}"
        line = next(x for x in text.splitlines() if x.startswith(m + " "))
        assert re.search(rf"\s{re.escape(expected)}\s", line), (m, expected, line)


def test_headline_counts_in_the_demo_match_the_tables(ds):
    from io import StringIO
    import contextlib

    from local_model_eval_history.demo import run_demo

    buf = StringIO()
    with contextlib.redirect_stdout(buf):
        run_demo(ds)
    out = buf.getvalue()
    assert f"{len(ds.suite_runs)} full runs of a 106-task suite, 20 models" in out
    assert "teacher" in out and "no model is called" in out.lower()


def test_readme_blocks_are_the_report_output():
    """Every figure block in the README is exactly what ``report`` prints now (the README is checked, not trusted)."""
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    blocks = re.findall(r"<!-- report:(\w+) -->\n```text\n(.*?)\n```\n", text, flags=re.DOTALL)
    assert {name for name, _ in blocks} == set(SECTIONS), "every section is shown once in the README"
    from local_model_eval_history.data import load

    ds = load(ROOT / "data")
    for name, body in blocks:
        assert body == render(ds, name), f"README block {name!r} differs from `report --section {name}`"


def test_figures_quoted_in_the_readme_prose_are_what_the_tables_give(ds):
    """The README's prose repeats a few figures outside the report blocks; each is recomputed here."""
    from local_model_eval_history import analysis as an

    text = " ".join((ROOT / "README.md").read_text(encoding="utf-8").split())
    n = an.noise(ds)
    assert f"about {n.pooled_sd:.1f} points" in text
    # D1: one run of each model, the difference of two single runs, one post-fix run against the old primary's mean
    d1 = next(d for d in ds.routing_decisions if d.decision_id == "D1")
    runs = ds.runs_by_id()
    assert f"{runs[d1.cited_runs[0]].composite:.1f} against {runs[d1.cited_runs[1]].composite:.1f}" in text
    assert f"about {n.pooled_sd * 2 ** 0.5:.1f} points" in text
    rows = {m.model: m for m in an.model_rows(ds, after_fix=True)}
    assert f"no-speed score of {rows['qwen3.8:27b'].nospeed_mean:.1f}" in text
    assert len(rows["qwen3:32b"].runs) == 6
    assert f"a mean of {rows['qwen3:32b'].nospeed_mean:.1f} over six post-fix runs" in text
    # D2: the means of the cited runs and the two same-day pairs
    d2 = next(d for d in ds.routing_decisions if d.decision_id == "D2")
    new = [runs[r].composite for r in d2.cited_runs if r.startswith("qwen3-coder")]
    old = [runs[r].composite for r in d2.cited_runs if r.startswith("qwen2.5-coder")]
    assert f"differing by {sum(new) / 3 - sum(old) / 2:.1f} ({sum(new) / 3:.1f} against {sum(old) / 2:.1f})" in text
    e1, s1, n1 = an.flaky_tasks(ds, [r for r in d2.cited_runs if r.startswith("qwen3-coder")])
    e2, s2, n2 = an.flaky_tasks(ds, [r for r in d2.cited_runs if r.startswith("qwen2.5-coder")])
    assert f"{e1} tasks with full credit in every run, {s1} in some and {n1} in none for the new primary against {e2}, {s2} and {n2}" in text
    assert "by 2.4 and 3.8" in text and round(new[0] - old[0], 1) == 2.4 and round(new[2] - old[1], 1) == 3.8
    # timeouts: overall share and the vision model's rate
    oc = {o.label: o for o in an.outcomes_by_difficulty(ds)}
    assert f"{100 * oc['all'].timeout / oc['all'].results:.1f}% hit the wall-clock limit" in text
    vl = rows["qwen3-vl:32b"]
    assert 0.2 < vl.timeouts_per_run / 106 < 0.25 and "about one task in four" in text
    # category claims: the two columns below 80 and 83 for every model, and the dip's timeouts
    ct = an.category_table(ds)
    col = {p: i for i, p in enumerate(ct.prefixes)}
    assert max(vals[col["cr"]] for _, vals in ct.rows) < 80.5 and "above 80 on the first" in text
    assert max(vals[col["ct"]] for _, vals in ct.rows) < 83.5 and "above 83 on the second" in text
    dip = ds.results_by_run()["nemotron-3-nano:30b-a3b-fp16|2026-11-02T08:04"]
    assert sum(1 for r in dip.values() if r.outcome == "timeout") == 24 and "timed out on 24 tasks" in text
    # the vision model: three zeros in seven runs, the other four between 13 and 43 on the retrieval category
    d3 = next(d for d in ds.routing_decisions if d.decision_id == "D3")
    by_run = ds.results_by_run()
    rb = [t.task_id for t in ds.suite_tasks if t.category == "retrieval_basic"]
    scores = sorted(sum(by_run[r][t].quality for t in rb) / len(rb) for r in d3.cited_runs)
    assert scores[:3] == [0.0, 0.0, 0.0] and 13 <= scores[3] and scores[-1] < 43.5 and len(scores) == 7
    assert "three zeros in seven runs" in text and "between 13 and 43" in text
    # the unscored-grader claims
    assert {d.task_id for d in an.never_full_credit(ds)} == {"cr-01", "ct-01"}
    cc = {c.label: c for c in an.criterion_change(ds, "cr-03", "2026-11-02")}
    assert f"0 of {cc['before'].runs} earlier runs to {cc['after'].full_credit} of {cc['after'].runs} later runs" in text


def test_response_guard_claims_in_the_docs_match_the_table(ds):
    """README and SCHEMA say 7 runs of 4 models record `benchmark`, all from 2026-11-06, and that the two top rows of the
    lead table are exactly among them."""
    from local_model_eval_history import analysis as an

    text = " ".join((ROOT / "README.md").read_text(encoding="utf-8").split())
    on = [r for r in ds.suite_runs if r.response_guards == "benchmark"]
    assert len(on) == 7 and len({r.model for r in on}) == 4
    assert all(r.started_local >= "2026-11-06" for r in on)
    assert all(r.response_guards == "unrecorded" for r in ds.suite_runs if r not in on)
    assert len(ds.suite_runs) - len(on) == 79
    rows = an.model_rows(ds, after_fix=True)
    assert all(r.response_guards == "benchmark" for m in rows[:2] for r in m.runs)
    assert {m.model for m in rows[:2]} == {"qwen3.8:27b", "qwen3.6:35b"} and len(rows[0].runs) == 1 and len(rows[1].runs) == 2
    assert "for 7 runs of 4 models" in text and "the other 79" in text and "**not established**" in text


def test_the_guard_mode_is_recorded_for_every_run_from_2026_11_06_and_none_before(ds):
    """The README says: every run from 2026-11-06 on records `benchmark`, none earlier does."""
    from_then = [r for r in ds.suite_runs if r.started_local[:10] >= "2026-11-06"]
    earlier = [r for r in ds.suite_runs if r.started_local[:10] < "2026-11-06"]
    assert from_then and all(r.response_guards == "benchmark" for r in from_then)
    assert earlier and all(r.response_guards == "unrecorded" for r in earlier)
    text = " ".join((ROOT / "README.md").read_text(encoding="utf-8").split())
    assert "Every run from 2026-11-06 on records `benchmark` and none earlier does" in text


def test_overshoot_line_is_in_the_report_and_matches_the_records(ds):
    from local_model_eval_history import analysis as an

    ov = an.holdout_overshoot(ds)
    assert ov is not None and 600 < ov.timeout_shortest_s < ov.timeout_longest_s < 701
    assert round(ov.longest_other_s) == 940 and ov.longest_other_role == "base"
    out = " ".join(render(ds, "repo").split())
    assert "Runs that hit a limit lasted 612 to 700 s, past the limit" in out
    assert "the records do not say what the extra time is" in out


def test_niah_wrong_answer_count_pattern_stated_in_the_docs(ds):
    """17 of 18 runs: harness wrong_answers = single `wrong` rows + multi `wrong` or `partial` rows; the other differs by one."""
    off = []
    for r in ds.niah_runs:
        ps = [p for p in ds.niah_probes if p.run_id == r.run_id]
        expect = sum(1 for p in ps if p.kind == "single" and p.outcome == "wrong") + sum(
            1 for p in ps if p.kind == "multi" and p.outcome in ("wrong", "partial")
        )
        if expect != r.wrong_answers:
            off.append((r.run_id, r.wrong_answers, expect))
    assert off == [("nemotron-3.5-lightning:30b|q8_0|65536", 2, 1)]


def test_time_limit_claims_match_the_records(ds):
    """No teacher or fine-tuned held-out run lasted over 330 s; only the base arm timed out; its recorded limit is 600 s."""
    from local_model_eval_history import analysis as an

    dur = {d.role: d for d in an.holdout_durations(ds)}
    assert max(dur[r].longest_s for r in ("teacher", "fine-tuned v1", "fine-tuned v2")) < 330
    assert dur["base"].recorded_limits_s == (600,)
    assert all(dur[r].recorded_limits_s == () for r in ("teacher", "fine-tuned v1", "fine-tuned v2"))
    text = " ".join((ROOT / "README.md").read_text(encoding="utf-8").split())
    assert round(dur["teacher"].longest_s) == 248 and round(max(dur[r].longest_s for r in dur if r != "base")) == 328
    assert "330 seconds" in text and "timed out on 39 of its 60 tasks" in text and "(the longest is 328)" in text
    assert "no teacher run lasted longer than 248 seconds" in text


def test_series_spans_quoted_in_the_readme(ds):
    from local_model_eval_history import analysis as an

    spans = {m: max(v for _, v in pts) - min(v for _, v in pts) for m, pts in an.run_series(ds)}
    assert round(spans["qwen3-vl:32b"], 1) == 7.8 and round(spans["nemotron-3-nano:30b-a3b-fp16"], 1) == 12.3
    others = [s for m, s in spans.items() if m not in ("qwen3-vl:32b", "nemotron-3-nano:30b-a3b-fp16")]
    assert max(others) < 4.0  # "most repeated models stay inside a band of a few points"
    text = " ".join((ROOT / "README.md").read_text(encoding="utf-8").split())
    assert "qwen3-vl spans 7.8 points and nemotron-3-nano 12.3" in text


def test_no_section_name_is_missing_from_the_builders():
    assert set(report.SECTIONS) == set(report._BUILDERS)
