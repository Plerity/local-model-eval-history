"""Plain-text tables. Every figure in the README's tables is produced here and pasted unchanged.

Rounding rule, stated once: a stored value is formatted with Python's ``format`` at the precision shown (scores 0-100
at one decimal, rates 0-1 at three decimals, percentages at one decimal). No figure is rounded twice.
"""

from __future__ import annotations

from collections.abc import Sequence
import textwrap

from . import analysis as an
from .data import Dataset

SECTIONS = ("suite", "categories", "noise", "tasks", "decisions", "repo", "niah", "rag")


def table(headers: Sequence[str], rows: Sequence[Sequence[object]], *, left: int = 1) -> str:
    """Fixed-width table; the first ``left`` columns are left-aligned, the others right-aligned."""
    cells = [[str(c) for c in r] for r in rows]
    widths = [max(len(headers[i]), *(len(r[i]) for r in cells)) if cells else len(headers[i]) for i in range(len(headers))]

    def line(vals: Sequence[str]) -> str:
        parts = [v.ljust(widths[i]) if i < left else v.rjust(widths[i]) for i, v in enumerate(vals)]
        return "  ".join(parts).rstrip()

    out = [line(headers), line(["-" * w for w in widths])]
    out.extend(line(r) for r in cells)
    return "\n".join(out)


def wrap(text: str, width: int = 118) -> str:
    """Wrap each over-long line of a prose paragraph; shorter lines and indentation are kept."""
    out = []
    for line in text.split("\n"):
        indent = line[: len(line) - len(line.lstrip())]
        out.append(textwrap.fill(line, width, initial_indent="", subsequent_indent=indent + "  ") if len(line) > width else line)
    return "\n".join(out)


def pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def interval(lo: float, hi: float) -> str:
    return f"{100 * lo:.1f}-{100 * hi:.1f}%"


# == Suite ==


def suite(ds: Dataset) -> str:
    post = an.model_rows(ds, after_fix=True)
    pre = an.model_rows(ds, after_fix=False)
    n_runs = sum(len(m.runs) for m in post)
    rows = [
        (
            m.model, len(m.runs), m.last, f"{m.nospeed_mean:.1f}", f"{m.nospeed_min:.1f}-{m.nospeed_max:.1f}",
            f"{m.composite_mean:.1f}", f"{m.quality_mean:.1f}", f"{m.tool_mean:.1f}", f"{m.timeouts_per_run:.1f}",
        )
        for m in post
    ]
    head = (
        f"Suite of {len(ds.suite_tasks)} tasks, full runs after the 2026-10-19 harness fix: {n_runs} runs, "
        f"{len(post)} models.\n"
    )
    t = table(("model", "runs", "last run", "no-speed", "min-max", "composite", "quality", "tool acc", "timeouts/run"), rows)
    note = (
        "\nno-speed = (5 quality + 3 tool accuracy) / 8 per run, then the mean over the model's runs (min-max over runs)."
        "\ncomposite, quality and tool acc are the suite's recorded run aggregates, averaged over runs; the composite"
        "\nholds a speed term (wall-clock seconds on a shared GPU). A timed-out task counts as not completed."
        "\nDifferences smaller than the run-to-run noise (section noise) do not rank models."
    )
    out = head + t + note
    if pre:
        pre_rows = [
            (m.model, len(m.runs), m.first, f"{m.nospeed_mean:.1f}", f"{m.composite_min:.1f}-{m.composite_max:.1f}")
            for m in pre
        ]
        out += (
            "\n\nFull runs before the harness fix (11 prompt-dependent tasks were scored on a truncated prompt; not"
            "\ncomparable with the table above):\n"
            + table(("model", "runs", "first run", "no-speed", "composite min-max"), pre_rows)
        )
    return out


def noise(ds: Dataset) -> str:
    n = an.noise(ds)
    rows = []
    for r in n.rows:
        if r.model == n.leader:
            rows.append((r.model, r.runs, f"{r.mean:.1f}", "leader", "", "", ""))
        else:
            rows.append(
                (
                    r.model, r.runs, f"{r.mean:.1f}", f"{r.diff_to_leader:+.1f}", f"{r.z:+.1f}",
                    f"{r.bootstrap_lo:+.1f} to {r.bootstrap_hi:+.1f}", "yes" if r.indistinguishable else "no",
                )
            )
    same = sum(1 for r in n.rows if r.indistinguishable and r.model != n.leader)
    head = (
        f"Run-to-run noise of the no-speed score: pooled sd {n.pooled_sd:.2f} points, from {n.models_used} models with\n"
        f"two or more runs ({n.runs_used} runs). Median per-model sd {n.median_sd:.2f}; largest {n.largest_sd:.2f}"
        f" ({n.largest_sd_model}).\nHighest mean: {n.leader} ({next(r.runs for r in n.rows if r.model == n.leader)} run).\n"
    )
    t = table(("model", "runs", "mean", "vs leader", "z", "task-bootstrap 95% CI", "same as leader"), rows)
    core = an.core_check(ds)
    same_order = " (the same order)" if core.spearman == 1.0 else ""
    foot = (
        f"\n\n{same} of {len(n.rows) - 1} other models cannot be told apart from the leader (|z| < 2 and the"
        "\ninterval of the per-task difference holds 0)."
        "\nz = difference of means / (pooled sd x sqrt(1/n + 1/n_leader)). The interval resamples the tasks of each"
        "\nmodel's latest run (2000 resamples, fixed seed). Both treat runs as independent draws; runs of one model were"
        "\nmade days apart on a shared GPU, so the sd is an estimate from few models, not a guarantee."
        f"\nDropping the {len(an.CORE_EXCLUDED)} tasks with a known or found grader defect leaves {core.core_tasks} tasks;"
        f"\nthe ranking of the {core.models} models has Spearman rho {core.spearman:.3f} between the two untrimmed rankings"
        f"{same_order}."
        "\nBoth top-5 lines use untrimmed per-task means (every task counts; the suite's own best-and-worst trim is not"
        "\napplied), so third and fourth can swap relative to the lead table."
        f"\nTop 5 on all tasks:  {', '.join(core.top5_all)}"
        f"\nTop 5 on core tasks: {', '.join(core.top5_core)}"
    )
    return head + t + foot


def categories(ds: Dataset) -> str:
    ct = an.category_table(ds)
    t = table(
        ("model", *ct.prefixes),
        [(model, *(f"{v:.0f}" for v in vals)) for model, vals in ct.rows],
    )
    legend = "; ".join(f"{p} {ct.names[p]} ({ct.sizes[p]})" for p in ct.prefixes)
    series = an.run_series(ds)
    width = max(len(m) for m, _ in series)
    st = "\n".join(f"{m:<{width}}  " + "  ".join(f"{d} {v:5.1f}" for d, v in pts) for m, pts in series)
    return (
        "Mean quality by task category over each model's post-fix runs, whole numbers (column = task-id prefix, task counts in\n"
        "the legend; in one run a 5-task category moves in steps of 20 points):\n"
        + t
        + "\n\n"
        + wrap(legend, 118)
        + f"\n\nRun-by-run no-speed score, oldest first, for the {len(series)} models with five or more post-fix runs"
        f" (month-day of the run):\n{st}"
    )


def tasks(ds: Dataset) -> str:
    parts = []
    nfc = an.never_full_credit(ds)
    zt = an.constant_zero_tool_accuracy(ds)
    n_runs = len(ds.suite_runs)
    parts.append(
        wrap(
            f"Tasks that no run earned full credit on, across all {n_runs} full runs: "
            + (", ".join(f"{d.task_id} ({d.category}, best mean quality {d.mean_quality:.1f})" for d in nfc) or "none")
            + "\nTasks whose tool accuracy was 0.0 in every run: "
            + (", ".join(f"{d.task_id} ({d.category})" for d in zt) or "none")
            + "\nA keyword grader that nobody can satisfy measures the grader, not the models."
        )
    )
    oc = an.outcomes_by_difficulty(ds)
    parts.append(
        "Outcomes of every task result by task difficulty (timeouts are wall-clock limits, set per difficulty):\n"
        + table(
            ("difficulty", "results", "ok", "timeout", "error", "ungrounded"),
            [(o.label, o.results, o.ok, f"{o.timeout} ({pct(o.timeout / o.results)})", o.error, o.ungrounded) for o in oc],
        )
    )
    cc = an.criterion_change(ds, "cr-03", "2026-11-02")
    parts.append(
        "Task cr-03, whose scoring criterion was changed on 2026-11-02 (hour not recorded), by run date:\n"
        + table(
            ("runs dated", "runs", "mean quality", "full credit"),
            [(c.label, c.runs, f"{c.mean_quality:.1f}", f"{c.full_credit} of {c.runs}") for c in cc],
        )
    )
    fl = an.flood_effect(ds)
    parts.append(
        "Mean quality on the 11 tasks hit by the prompt truncation (models with full runs on both sides of the fix):\n"
        + table(
            ("model", "runs before", "before", "runs after", "after"),
            [(f.model, f.runs_before, f"{f.quality_before:.1f}", f.runs_after, f"{f.quality_after:.1f}") for f in fl],
        )
    )
    st = an.by_state_dependence(ds)
    parts.append(
        "Post-fix runs by what outside state a task needs (no-speed score over every result of those tasks):\n"
        + table(
            ("state needed", "tasks", "mean no-speed", "timeout rate"),
            [(s.state, s.tasks, f"{s.mean_nospeed:.1f}", pct(s.timeout_rate)) for s in st],
        )
    )
    c = an.coupling(ds)
    parts.append(
        f"Coupled tasks ({c.pairs} post-fix results of tasks that read a file another task should have written):\n"
        f"  writer task earned full credit: {c.writer_full} results, mean quality {c.mean_quality_when_writer_full:.1f}\n"
        f"  writer task did not:            {c.writer_not_full} results, mean quality "
        + (f"{c.mean_quality_when_writer_not_full:.1f}" if c.mean_quality_when_writer_not_full is not None else "n/a")
    )
    return "\n\n".join(parts)


def decisions(ds: Dataset) -> str:
    parts = []
    for d in ds.routing_decisions:
        cited = an.recompute_decision(ds, d)
        parts.append(
            f"{d.decision_id}  {d.date}  {d.role}\n  {d.change}\n"
            + table(
                ("cited figure", "recorded", "recomputed", "match"),
                [(c.label, c.recorded, c.recomputed, "n/a" if c.match is None else ("yes" if c.match else "NO")) for c in cited],
            )
        )
        if d.decision_id == "D1":
            n, na, nb, below = an.category_comparison(ds, d.cited_runs[0], d.cited_runs[1])
            parts.append(
                f"  On the {n} tasks the truncation did not affect, no-speed {na:.1f} against {nb:.1f}; categories where the\n"
                "  new primary scored lower on mean quality: "
                + ("; ".join(f"{g.category} {g.a:.1f} vs {g.b:.1f}" for g in below) or "none")
                + "\n  One run of each model, both before the harness fix."
            )
        if d.decision_id == "D2":
            new = [r for r in d.cited_runs if r.startswith("qwen3-coder")]
            old = [r for r in d.cited_runs if r.startswith("qwen2.5-coder")]
            e1, s1, n1 = an.flaky_tasks(ds, new)
            e2, s2, n2 = an.flaky_tasks(ds, old)
            parts.append(
                wrap(
                    f"  Tasks with full credit in every run / in some runs only / in none: new primary ({len(new)} runs) "
                    f"{e1} / {s1} / {n1}; old primary ({len(old)} runs) {e2} / {s2} / {n2}."
                )
            )
    return "\n\n".join(parts)


# == Repository tasks ==


def repo(ds: Dataset) -> str:
    rows = an.holdout_rows(ds)
    t = table(
        ("arm", "model", "tasks", "scored", "solved", "solve rate (95% CI)", "timed out", "verifier failed", "unscored"),
        [
            (
                r.role, r.model, r.tasks, r.scored, r.passed,
                (
                    f"{pct(r.passed / r.scored)} ({interval(r.lo, r.hi)})"
                    if r.scored and r.lo is not None and r.hi is not None
                    else "no scored run"
                ),
                r.timed_out, r.verifier_failed, r.errored,
            )
            for r in rows
        ],
        left=2,
    )
    pairs = an.holdout_pairs(ds)
    pt = table(
        ("arm A", "arm B", "common tasks", "only A solved", "only B solved", "exact McNemar p"),
        [(p.a, p.b, p.common, p.only_a, p.only_b, "<0.001" if p.p < 0.001 else f"{p.p:.3f}") for p in pairs],
        left=2,
    )
    teacher = next((r for r in rows if r.role == "teacher"), None)
    if teacher is None:
        slot = "Teacher arm: no held-out run recorded."
    elif teacher.scored == 0:
        slot = (
            f"Teacher arm: all {teacher.errored} tasks have only runs that errored at sandbox setup; none is scored."
            f" Newest teacher held-out run {teacher.newest_run}."
        )
    elif teacher.errored == 0:
        slot = (
            f"Teacher arm: all {teacher.tasks} tasks scored on a first attempt (runs that errored at sandbox setup are not"
            f" attempts and are not counted). Newest run {teacher.newest_run}."
        )
    else:
        slot = (
            f"Teacher arm: {teacher.scored} of {teacher.tasks} tasks scored on a first attempt; {teacher.errored} tasks have only"
            f" runs that errored at sandbox setup (not counted as failures). Newest run {teacher.newest_run}."
        )
    base = next((r for r in rows if r.role == "base"), None)
    base_note = (
        f"\nThe base arm timed out on {base.timed_out} of its {base.scored - base.passed} misses, so its rate says little about"
        " what it could do with a longer budget."
        if base and base.timed_out
        else ""
    )
    by_class, by_source = an.teacher_pool(ds)
    vac_n, vac_first = an.vacuous_counts(ds)
    dur = an.holdout_durations(ds)
    dur_text = "Longest held-out run of each arm, any attempt (seconds); a wall-clock limit is recorded only on a run that hit it:\n" + table(
        ("arm", "model", "runs", "longest run", "limit recorded"),
        [(d.role, d.model, d.runs, f"{d.longest_s:.0f}", ", ".join(f"{x} s" for x in d.recorded_limits_s) or "none recorded") for d in dur],
        left=2,
    )
    ov = an.holdout_overshoot(ds)
    if ov:
        dur_text += "\n" + wrap(
            f"Runs that hit a limit lasted {ov.timeout_shortest_s:.0f} to {ov.timeout_longest_s:.0f} s, past the limit, and the longest run"
            f" that did not time out lasted {ov.longest_other_s:.0f} s (the {ov.longest_other_role} arm; error class"
            f" '{ov.longest_other_class}'); the records do not say what the extra time is."
        )
    return (
        "Held-out repository tasks (60 tasks; the repository's own tests are the grader), first attempt per task:\n"
        + t
        + "\n\nPaired comparisons on the tasks both arms were scored on:\n"
        + pt
        + "\n\n"
        + wrap(
            f"{slot}\nA run that exceeded its wall-clock budget counts as not solved; a task whose runs all errored before it"
            " started is 'unscored', not a failure, and is left out of the rate." + base_note
        )
        + "\n\n"
        + dur_text
        + "\n\nTeacher, first attempt on the pool of tasks outside the held-out list, by task class (the training task lists"
        "\nwere drawn from this pool, so these passes are not an evaluation):\n"
        + table(
            ("task class", "tasks", "solved", "solve rate (95% CI)"),
            [(r.group, r.tasks, r.passed, f"{pct(r.passed / r.tasks)} ({interval(r.lo, r.hi)})") for r in by_class],
        )
        + "\n\nTeacher pool by where the task came from ('unrecorded' = runs made before the field existed):\n"
        + table(
            ("source", "tasks", "solved", "solve rate (95% CI)"),
            [(r.group, r.tasks, r.passed, f"{pct(r.passed / r.tasks)} ({interval(r.lo, r.hi)})") for r in by_source],
        )
        + f"\n\nA pass counts as a solve only if the harness did not mark it vacuous (the tests passed but no source file changed,"
        f"\nso they were already green before the patch). The harness marked {vac_n} runs vacuous; {vac_first} of them are first"
        "\nattempts that would otherwise have counted as solves."
    )


# == Needle recall ==


def niah(ds: Dataset) -> str:
    rows = an.niah_rows(ds)
    t = table(
        (
            "model", "kv cache", "context", "think", "single found", "single recall (95% CI)", "missed: wrong",
            "missed: no answer", "multi recall", "prompts cut",
        ),
        [
            (
                r.run.model, r.run.kv_cache_type, r.run.num_ctx, r.run.think, f"{r.single_found}/{r.run.single_probes}",
                f"{pct(r.single_found / r.run.single_probes)} ({interval(r.lo, r.hi)})", r.single_wrong,
                r.single_budget_out, f"{r.run.multi_recall:.3f}", r.run.truncated,
            )
            for r in rows
        ],
        left=4,
    )
    weak = [r for r in rows if r.run.single_recall < 1.0]
    depths = [f"{d:.2f}" for d in an.niah_depth_grid(ds, weak[0].run.run_id)] if weak else []
    grid = table(
        ("model | cache | context", *depths),
        [
            (r.run.run_id, *(f"{a}/{b}" for a, b in an.niah_depth_grid(ds, r.run.run_id).values()))
            for r in weak
        ],
    )
    return (
        "Long-context needle recall, one run per row (10 depths x 3 trials = 30 single-needle probes; 3 multi-needle\n"
        "probes of 10 needles each, so the multi recall moves in large steps):\n"
        + t
        + "\nmissed: wrong = a single-needle probe answered with another needle's code; missed: no answer = the probe used its"
        "\nwhole output-token budget without answering; prompts cut = prompts the server reported as truncated."
        "\n\nKey-value cache type, same model and context length (single-needle probes found, exact Fisher test):\n"
        + table(
            ("model", "context", "f16 found", "q8_0 found", "p"),
            [(c.model, c.num_ctx, f"{c.f16_found}/{c.n}", f"{c.q8_found}/{c.n}", f"{c.p:.3f}") for c in an.niah_cache_comparison(ds)],
        )
        + "\n\nSingle-needle probes found, by depth in the filler (0.05 = near the start), runs below full recall:\n"
        + grid
    )


# == Weekly answer recall ==


def rag(ds: Dataset) -> str:
    t = table(
        ("run (UTC)", "epoch", "generator", "answer recall", "retrieval ceiling", "vital recall", "gold-source citations", "latency ms"),
        [
            (
                r.timestamp_utc.replace("T", " "), r.corpus_epoch, r.generator, f"{r.nugget_recall:.3f}",
                f"{r.context_nugget_recall:.3f}", f"{r.vital_recall:.3f}", f"{r.citation_gold_rate:.3f}", f"{r.mean_latency_ms:.0f}",
            )
            for r in ds.rag
        ],
        left=3,
    )
    out = an.rag_outlier(ds)
    ep = an.rag_epoch_summary(ds)
    et = table(
        ("epoch", "first", "last", "rows", "mean answer recall", "sd", "mean ceiling"),
        [(e, a, b, n, f"{m:.3f}", "n/a" if s is None else f"{s:.3f}", f"{c:.3f}") for e, a, b, n, m, s, c in ep],
    )
    low_row = next(r for r in ds.rag if r.timestamp_utc == out.timestamp)
    nxt = next((r for r in ds.rag if r.corpus_epoch > low_row.corpus_epoch and r.generator == low_row.generator), None)
    only = sum(1 for r in ds.rag if r.corpus_epoch == low_row.corpus_epoch and r.generator != "extractive") == 1
    follow = (
        f" The same generator scored {nxt.nugget_recall:.3f} on {nxt.timestamp_utc[:10]}, under the next corpus fingerprint"
        f" (retrieval ceiling {nxt.context_nugget_recall:.3f} against {low_row.context_nugget_recall:.3f})."
        if nxt
        else ""
    )
    return (
        "Answer recall of a fixed question set (24 questions) on a fingerprinted corpus, weekly. 'epoch' counts changes of the\n"
        "corpus fingerprint; rows of different epochs are different tests. The 'extractive' row is a no-model baseline.\n"
        + t
        + "\n\nBy epoch, model-generated rows:\n"
        + et
        + "\n\n"
        + textwrap.fill(
            f"Lowest value: {out.timestamp.replace('T', ' ')} UTC at {out.value:.3f}; the other model-generated rows have "
            f"median {out.median_others:.3f} (MAD {out.mad_others:.3f}, robust z {out.robust_z:.1f})."
            + (" It is the only model-generated row of its corpus epoch, so no row under the same fingerprint can be compared with it." if only else "")
            + follow
            + f" The records do not say why the value is low. The retrieved text held {low_row.context_nugget_recall:.3f} of the"
            f" weighted facts and the answer {low_row.nugget_recall:.3f}, which points at the answer side or at the corpus"
            " definition and does not decide between them.",
            width=118,
        )
    )


_BUILDERS = {
    "suite": suite,
    "categories": categories,
    "noise": noise,
    "tasks": tasks,
    "decisions": decisions,
    "repo": repo,
    "niah": niah,
    "rag": rag,
}


def render(ds: Dataset, section: str) -> str:
    if section == "all":
        return "\n\n".join(f"== {s} ==\n{_BUILDERS[s](ds)}" for s in SECTIONS)
    if section not in _BUILDERS:
        raise KeyError(section)
    return _BUILDERS[section](ds)
