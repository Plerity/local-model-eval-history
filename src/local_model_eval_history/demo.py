"""The replay demo: a fixed sequence of scenes over the recorded tables. Deterministic; calls no model."""

from __future__ import annotations

import sys
import textwrap
import time

from . import __version__
from . import analysis as an
from .data import Dataset
from .report import interval, pct, table


def _scene(title: str, pace: float) -> None:
    if pace:
        sys.stdout.flush()
        time.sleep(pace)
    print(f"\n--- {title}")


def run_demo(ds: Dataset, *, pace: float = 0.0) -> None:
    runs = ds.suite_runs
    models = sorted({r.model for r in runs})
    first = min(r.started_local for r in runs)[:10]
    last = max(r.started_local for r in runs)[:10]
    print(f"local-model-eval-history {__version__}: replay of recorded evaluations. No model is called.")
    print(f"{len(runs)} full runs of a {len(ds.suite_tasks)}-task suite, {len(models)} models, {first} to {last}.")

    _scene("1. How did the models score? (after the 2026-10-19 harness fix)", pace)
    rows = an.model_rows(ds, after_fix=True)
    print(
        table(
            ("model", "runs", "no-speed", "min-max", "timeouts/run"),
            [(m.model, len(m.runs), f"{m.nospeed_mean:.1f}", f"{m.nospeed_min:.1f}-{m.nospeed_max:.1f}", f"{m.timeouts_per_run:.1f}") for m in rows[:8]],
        )
    )
    print(f"(top 8 of {len(rows)}; no-speed = quality and tool accuracy only; speed was measured on a shared GPU)")
    print(
        textwrap.fill(
            "(the top two rows' runs record answer post-processing, which can add text the keyword grader matches; no run "
            "before 2026-11-06 records it, so their lead over the rest is not established)",
            width=100,
        )
    )

    _scene("2. Is the order real?", pace)
    n = an.noise(ds)
    same = [r.model for r in n.rows if r.indistinguishable and r.model != n.leader]
    print(f"Run-to-run sd of one model: {n.pooled_sd:.2f} points. Highest mean: {n.leader} ({next(r.runs for r in n.rows if r.model == n.leader)} run).")
    print(f"{len(same)} of {len(n.rows) - 1} other models cannot be told apart from it:")
    print("  " + ", ".join(same))

    _scene("3. Did the routing decisions hold up when recomputed?", pace)
    for d in ds.routing_decisions:
        cited = an.recompute_decision(ds, d)
        stated = [c for c in cited if c.match is not None]
        if not stated:
            print(f"{d.decision_id} {d.date} {d.role}: no figure to match; the tables show {cited[0].recomputed} ({cited[0].label})")
            continue
        ok = sum(1 for c in stated if c.match)
        print(f"{d.decision_id} {d.date} {d.role}: {ok} of {len(stated)} cited figures reproduced")
        for c in stated:
            if not c.match:
                print(f"    recorded {c.recorded}, the tables give {c.recomputed}: {c.label}")

    _scene("4. Is the grader sound?", pace)
    nfc = an.never_full_credit(ds)
    print(
        "No run earned full credit on: "
        + ", ".join(d.task_id for d in nfc)
        + f" (all {len(runs)} runs). Tool accuracy 0.0 in every run: "
        + ", ".join(d.task_id for d in an.constant_zero_tool_accuracy(ds))
    )
    for change in an.criterion_change(ds, "cr-03", "2026-11-02"):
        print(f"cr-03, runs {change.label}: full credit in {change.full_credit} of {change.runs}")

    _scene("5. Held-out repository tasks (the repository's own tests grade)", pace)
    print(
        table(
            ("arm", "scored", "solved", "solve rate (95% CI)", "unscored"),
            [
                (
                    r.role, r.scored, r.passed,
                    f"{pct(r.passed / r.scored)} ({interval(r.lo, r.hi)})"
                    if r.scored and r.lo is not None and r.hi is not None
                    else "no scored run",
                    r.errored,
                )
                for r in an.holdout_rows(ds)
            ],
        )
    )
    hold = {h.role: h for h in an.holdout_rows(ds)}
    longest = max(d.longest_s for d in an.holdout_durations(ds) if d.role != "base")
    print(f"base: {hold['base'].timed_out} of {hold['base'].scored} timed out; no teacher or fine-tuned run lasted over {longest:.0f} s")
    print("unscored = every run of the task errored before it started (sandbox setup); not counted as a failure")
    print("the teacher is a larger model: its gap to the two fine-tuned arms is size and training, not time; the tuned arms do not separate")

    print("\nEvery figure above is printed by `report`; the README lists what these records cannot show.")
