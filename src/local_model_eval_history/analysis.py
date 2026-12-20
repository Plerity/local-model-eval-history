"""The analyses behind every table. Pure functions over a loaded ``Dataset``; nothing here prints.

Two scores are used for the suite. The *composite* is what the suite recorded: 0.5 quality + 0.2 speed + 0.3 tool
accuracy. The *no-speed score* is (5 quality + 3 tool accuracy) / 8: the same two terms with the same relative weights
and without the speed term, which was measured as wall-clock seconds on a shared GPU.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Iterable
from dataclasses import dataclass
import math

from . import stats
from .data import Dataset, NiahRun, RagRow, RepoRun, RoutingDecision, SuiteRun, Task, TaskResult

# Tasks excluded from the "core" view: a grader or task defect is known or was found in the records (see the README).
CORE_EXCLUDED = ("bsr-01", "cr-01", "cr-03", "ct-01", "ct-04", "mh-01", "rs-01")

REPO_MODEL_ROLES = (
    ("qwen3:8b", "base"),
    ("qwen3:8b-repotask-sft-v1", "fine-tuned v1"),
    ("qwen3:8b-repotask-sft-v2", "fine-tuned v2"),
    ("qwen3.8:27b", "teacher"),
)
HOLDOUT_SCORABLE_ERRORS = frozenset({"sandbox_setup"})


def nospeed(quality: float, tool_accuracy: float) -> float:
    return (5 * quality + 3 * tool_accuracy) / 8


def task_composite(r: TaskResult) -> float:
    return 0.5 * r.quality + 0.2 * r.speed + 0.3 * r.tool_accuracy


def aggregate_run(results: Iterable[TaskResult]) -> dict[str, float]:
    """The suite's own aggregation, recomputed: drop the single best and worst task by composite (ties by task id),
    average quality and tool accuracy over the rest, average speed with the lowest ceil(n/8) scores trimmed."""
    rows = list(results)
    if len(rows) >= 15:
        rows = sorted(rows, key=lambda r: (task_composite(r), r.task_id))[1:-1]
    q = stats.mean([r.quality for r in rows])
    t = stats.mean([r.tool_accuracy for r in rows])
    speeds = sorted(r.speed for r in rows)
    if len(speeds) >= 10:
        speeds = speeds[max(1, (len(speeds) + 7) // 8) :]
    s = stats.mean(speeds)
    return {"quality": q, "tool_accuracy": t, "speed": s, "composite": 0.5 * q + 0.2 * s + 0.3 * t}


def full_credit(r: TaskResult) -> bool:
    return r.outcome == "ok" and r.quality >= 100.0


def run_nospeed(run: SuiteRun) -> float:
    return nospeed(run.quality, run.tool_accuracy)


# == Suite: per model ==


@dataclass(frozen=True)
class ModelRow:
    model: str
    runs: tuple[SuiteRun, ...]
    nospeed_mean: float
    nospeed_min: float
    nospeed_max: float
    composite_mean: float
    composite_min: float
    composite_max: float
    quality_mean: float
    tool_mean: float
    timeouts_per_run: float

    @property
    def first(self) -> str:
        return min(r.started_local for r in self.runs)[:10]

    @property
    def last(self) -> str:
        return max(r.started_local for r in self.runs)[:10]


def model_rows(ds: Dataset, *, after_fix: bool) -> list[ModelRow]:
    """One row per model over its full runs on one side of the 2026-10-19 harness fix, best first."""
    by_run = ds.results_by_run()
    groups: dict[str, list[SuiteRun]] = defaultdict(list)
    for r in ds.suite_runs:
        if r.after_harness_fix == after_fix:
            groups[r.model].append(r)
    rows = []
    for model, runs in groups.items():
        ns = [run_nospeed(r) for r in runs]
        cs = [r.composite for r in runs]
        timeouts = [sum(1 for x in by_run[r.run_id].values() if x.outcome == "timeout") for r in runs]
        rows.append(
            ModelRow(
                model, tuple(sorted(runs, key=lambda r: r.started_local)), stats.mean(ns), min(ns), max(ns),
                stats.mean(cs), min(cs), max(cs), stats.mean([r.quality for r in runs]),
                stats.mean([r.tool_accuracy for r in runs]), stats.mean(timeouts),
            )
        )
    rows.sort(key=lambda m: (-m.nospeed_mean, m.model))
    return rows


@dataclass(frozen=True)
class CategoryTable:
    prefixes: tuple[str, ...]  # task-id prefix of each category, in a fixed order
    names: dict[str, str]  # prefix -> category name
    sizes: dict[str, int]  # prefix -> number of tasks
    rows: tuple[tuple[str, tuple[float, ...]], ...]  # model, mean quality per category (post-fix runs), best model first


def category_table(ds: Dataset) -> CategoryTable:
    """Mean quality of each model's post-fix runs by task category (the order of rows follows the lead table)."""
    by_run = ds.results_by_run()
    names: dict[str, str] = {}
    members: dict[str, list[str]] = defaultdict(list)
    for t in ds.suite_tasks:
        prefix = t.task_id.split("-")[0]
        names[prefix] = t.category
        members[prefix].append(t.task_id)
    prefixes = tuple(sorted(names))
    rows = []
    for m in model_rows(ds, after_fix=True):
        vals = tuple(
            stats.mean([by_run[r.run_id][t].quality for r in m.runs for t in members[p]]) for p in prefixes
        )
        rows.append((m.model, vals))
    return CategoryTable(prefixes, names, {p: len(members[p]) for p in prefixes}, tuple(rows))


def run_series(ds: Dataset, *, min_runs: int = 5) -> list[tuple[str, list[tuple[str, float]]]]:
    """Run-by-run no-speed score (oldest first) for models with at least ``min_runs`` post-fix runs."""
    out = []
    for m in model_rows(ds, after_fix=True):
        if len(m.runs) >= min_runs:
            out.append((m.model, [(r.started_local[5:10], run_nospeed(r)) for r in m.runs]))
    return out


@dataclass(frozen=True)
class NoiseRow:
    model: str
    runs: int
    mean: float
    diff_to_leader: float
    z: float | None
    bootstrap_lo: float | None
    bootstrap_hi: float | None
    indistinguishable: bool


@dataclass(frozen=True)
class Noise:
    pooled_sd: float
    median_sd: float
    largest_sd: float
    largest_sd_model: str
    models_used: int
    runs_used: int
    leader: str
    rows: tuple[NoiseRow, ...]


def _latest(run_list: Iterable[SuiteRun]) -> SuiteRun:
    return max(run_list, key=lambda r: r.started_local)


def noise(ds: Dataset) -> Noise:
    """Run-to-run noise from models with repeated post-fix runs, then each model against the leader.

    ``z`` uses the pooled run-to-run standard deviation; a model is called indistinguishable when |z| < 2 AND the
    bootstrap interval of the per-task difference (latest run of each model, tasks resampled) contains 0.
    """
    rows = model_rows(ds, after_fix=True)
    by_run = ds.results_by_run()
    groups = [[run_nospeed(r) for r in m.runs] for m in rows]
    psd = stats.pooled_sd(groups)
    if psd is None:
        raise ValueError("no model has two post-fix runs")
    leader = rows[0]
    leader_scores = {t: nospeed(r.quality, r.tool_accuracy) for t, r in by_run[_latest(leader.runs).run_id].items()}
    out = []
    for m in rows:
        if m is leader:
            out.append(NoiseRow(m.model, len(m.runs), m.nospeed_mean, 0.0, None, None, None, True))
            continue
        diff = m.nospeed_mean - leader.nospeed_mean
        se = psd * math.sqrt(1 / len(m.runs) + 1 / len(leader.runs))
        z = diff / se
        mine = {t: nospeed(r.quality, r.tool_accuracy) for t, r in by_run[_latest(m.runs).run_id].items()}
        ids = sorted(mine)
        lo, hi = stats.paired_bootstrap_ci([mine[t] - leader_scores[t] for t in ids])
        indist = abs(z) < 2 and lo <= 0 <= hi
        out.append(NoiseRow(m.model, len(m.runs), m.nospeed_mean, diff, z, lo, hi, indist))
    sds = [(s, m.model) for g, m in zip(groups, rows, strict=True) if (s := stats.sd(g)) is not None]
    largest = max(sds, key=lambda x: (x[0], x[1]))
    return Noise(
        psd, stats.median([s for s, _ in sds]), largest[0], largest[1], len(sds),
        sum(len(g) for g in groups if len(g) >= 2), leader.model, tuple(out),
    )


@dataclass(frozen=True)
class CoreCheck:
    models: int
    spearman: float
    core_tasks: int
    top5_all: tuple[str, ...]
    top5_core: tuple[str, ...]


def core_check(ds: Dataset) -> CoreCheck:
    """Does the model ranking survive dropping the tasks with a known or found grader defect? Per model: the mean over
    its post-fix runs of the untrimmed per-task no-speed score, over all tasks and over the core tasks."""
    by_run = ds.results_by_run()
    tasks = [t.task_id for t in ds.suite_tasks]
    core = [t for t in tasks if t not in CORE_EXCLUDED]
    per_model_all: dict[str, list[float]] = defaultdict(list)
    per_model_core: dict[str, list[float]] = defaultdict(list)
    for run in ds.suite_runs:
        if not run.after_harness_fix:
            continue
        res = by_run[run.run_id]
        per_model_all[run.model].append(stats.mean([nospeed(res[t].quality, res[t].tool_accuracy) for t in tasks]))
        per_model_core[run.model].append(stats.mean([nospeed(res[t].quality, res[t].tool_accuracy) for t in core]))
    models = sorted(per_model_all)
    a = [stats.mean(per_model_all[m]) for m in models]
    c = [stats.mean(per_model_core[m]) for m in models]
    top_a = tuple(m for _, m in sorted(zip(a, models, strict=True), key=lambda x: (-x[0], x[1]))[:5])
    top_c = tuple(m for _, m in sorted(zip(c, models, strict=True), key=lambda x: (-x[0], x[1]))[:5])
    return CoreCheck(len(models), stats.spearman(a, c), len(core), top_a, top_c)


# == Suite: task diagnostics ==


@dataclass(frozen=True)
class TaskDiag:
    task_id: str
    category: str
    runs: int
    full_credit_rate: float
    mean_quality: float
    max_tool_accuracy: float
    timeout_rate: float


def task_diagnostics(ds: Dataset) -> list[TaskDiag]:
    by_task: dict[str, list[TaskResult]] = defaultdict(list)
    for r in ds.suite_results:
        by_task[r.task_id].append(r)
    cats = ds.tasks_by_id()
    out = []
    for tid in sorted(by_task):
        rs = by_task[tid]
        out.append(
            TaskDiag(
                tid, cats[tid].category, len(rs), sum(1 for r in rs if full_credit(r)) / len(rs),
                stats.mean([r.quality for r in rs]), max(r.tool_accuracy for r in rs),
                sum(1 for r in rs if r.outcome == "timeout") / len(rs),
            )
        )
    return out


def never_full_credit(ds: Dataset) -> list[TaskDiag]:
    return [d for d in task_diagnostics(ds) if d.full_credit_rate == 0.0]


def constant_zero_tool_accuracy(ds: Dataset) -> list[TaskDiag]:
    return [d for d in task_diagnostics(ds) if d.max_tool_accuracy == 0.0]


@dataclass(frozen=True)
class OutcomeCounts:
    label: str
    results: int
    ok: int
    timeout: int
    error: int
    ungrounded: int


def outcomes_by_difficulty(ds: Dataset) -> list[OutcomeCounts]:
    tasks = ds.tasks_by_id()
    counts: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for r in ds.suite_results:
        counts[tasks[r.task_id].difficulty][r.outcome] += 1
        counts["all"][r.outcome] += 1
    order = ["easy", "medium", "hard", "all"]
    return [
        OutcomeCounts(k, sum(counts[k].values()), counts[k]["ok"], counts[k]["timeout"], counts[k]["error"], counts[k]["ungrounded"])
        for k in order
        if k in counts
    ]


@dataclass(frozen=True)
class GraderChange:
    label: str
    runs: int
    mean_quality: float
    full_credit: int


def criterion_change(ds: Dataset, task_id: str, change_date: str) -> list[GraderChange]:
    """One task's quality in full runs before the change date, on it, and after. The hour of the change is not recorded."""
    by_run = ds.results_by_run()
    buckets: dict[str, list[TaskResult]] = {"before": [], "on the day": [], "after": []}
    for run in ds.suite_runs:
        day = run.started_local[:10]
        key = "before" if day < change_date else ("on the day" if day == change_date else "after")
        buckets[key].append(by_run[run.run_id][task_id])
    return [
        GraderChange(k, len(v), stats.mean([r.quality for r in v]), sum(1 for r in v if full_credit(r)))
        for k, v in buckets.items()
        if v
    ]


@dataclass(frozen=True)
class StateRow:
    state: str
    tasks: int
    mean_nospeed: float
    timeout_rate: float


def by_state_dependence(ds: Dataset) -> list[StateRow]:
    """Post-fix runs only: how the no-speed score and timeout rate differ by what outside state a task needs."""
    tasks = ds.tasks_by_id()
    post = {r.run_id for r in ds.suite_runs if r.after_harness_fix}
    groups: dict[str, list[TaskResult]] = defaultdict(list)
    for r in ds.suite_results:
        if r.run_id in post:
            groups[tasks[r.task_id].state_dependence].append(r)
    counts: dict[str, int] = defaultdict(int)
    for t in ds.suite_tasks:
        counts[t.state_dependence] += 1
    out = [
        StateRow(k, counts[k], stats.mean([nospeed(r.quality, r.tool_accuracy) for r in v]), sum(1 for r in v if r.outcome == "timeout") / len(v))
        for k, v in groups.items()
    ]
    out.sort(key=lambda s: (-s.mean_nospeed, s.state))
    return out


@dataclass(frozen=True)
class Coupling:
    pairs: int
    writer_full: int
    mean_quality_when_writer_full: float
    writer_not_full: int
    mean_quality_when_writer_not_full: float | None


def coupling(ds: Dataset) -> Coupling:
    """Tasks that read a scratch file another task should have written: their quality given that writer's outcome."""
    by_run = ds.results_by_run()
    full: list[float] = []
    notfull: list[float] = []
    for run in ds.suite_runs:
        if not run.after_harness_fix:
            continue
        res = by_run[run.run_id]
        for t in ds.suite_tasks:
            if not t.depends_on_task:
                continue
            (full if full_credit(res[t.depends_on_task]) else notfull).append(res[t.task_id].quality)
    return Coupling(
        len(full) + len(notfull), len(full), stats.mean(full) if full else float("nan"), len(notfull),
        stats.mean(notfull) if notfull else None,
    )


@dataclass(frozen=True)
class FloodRow:
    model: str
    runs_before: int
    quality_before: float
    runs_after: int
    quality_after: float


FLOOD_CATEGORIES = ("persona", "catalog_tool_use", "business_subscription_research")


def flood_effect(ds: Dataset) -> list[FloodRow]:
    """Mean quality on the 11 tasks the prompt truncation affected, for models with full runs on both sides of the fix."""
    by_run = ds.results_by_run()
    tasks = ds.tasks_by_id()
    ids = [t for t, x in tasks.items() if x.category in FLOOD_CATEGORIES]
    sides: dict[str, dict[bool, list[float]]] = defaultdict(lambda: {False: [], True: []})
    for run in ds.suite_runs:
        sides[run.model][run.after_harness_fix].append(stats.mean([by_run[run.run_id][t].quality for t in ids]))
    out = []
    for model, d in sorted(sides.items()):
        if d[False] and d[True]:
            out.append(FloodRow(model, len(d[False]), stats.mean(d[False]), len(d[True]), stats.mean(d[True])))
    return out


# == Decisions ==


@dataclass(frozen=True)
class Cited:
    label: str
    recorded: str
    recomputed: str
    match: bool | None  # None: the decision states no figure to match


def recompute_decision(ds: Dataset, d: RoutingDecision) -> list[Cited]:
    runs = ds.runs_by_id()
    by_run = ds.results_by_run()
    out = []
    if d.cited_metric == "composite":
        for rid, rec in zip(d.cited_runs, d.cited_values, strict=True):
            got = f"{runs[rid].composite:.1f}"
            out.append(Cited(rid, rec, got, got == rec))
    elif d.cited_metric == "retrieval_basic_zero_runs":
        tasks = ds.tasks_by_id()
        ids = [t for t, x in tasks.items() if x.category == "retrieval_basic"]
        zeros = sum(1 for rid in d.cited_runs if stats.mean([by_run[rid][t].quality for t in ids]) == 0.0)
        stated = d.cited_values[0]  # empty when the decision states no count; then there is nothing to match
        label = f"runs of {runs[d.cited_runs[0]].model} with the category at 0.0 (of {len(d.cited_runs)})"
        out.append(Cited(label, stated or "no count stated", str(zeros), (str(zeros) == stated) if stated else None))
    else:
        raise ValueError(f"unknown cited metric {d.cited_metric!r}")
    return out


@dataclass(frozen=True)
class CategoryGap:
    category: str
    a: float
    b: float


def category_comparison(ds: Dataset, run_a: str, run_b: str) -> tuple[int, float, float, list[CategoryGap]]:
    """Run A against run B on the tasks the prompt truncation did not affect: (tasks, A's no-speed, B's no-speed,
    categories where A scored below B on mean quality)."""
    by_run = ds.results_by_run()
    tasks = [t for t in ds.suite_tasks if t.category not in FLOOD_CATEGORIES]
    ra, rb = by_run[run_a], by_run[run_b]
    na = stats.mean([nospeed(ra[t.task_id].quality, ra[t.task_id].tool_accuracy) for t in tasks])
    nb = stats.mean([nospeed(rb[t.task_id].quality, rb[t.task_id].tool_accuracy) for t in tasks])
    cats: dict[str, list[Task]] = defaultdict(list)
    for t in tasks:
        cats[t.category].append(t)
    below = []
    for c, ts in sorted(cats.items()):
        qa = stats.mean([ra[t.task_id].quality for t in ts])
        qb = stats.mean([rb[t.task_id].quality for t in ts])
        if qa < qb:
            below.append(CategoryGap(c, qa, qb))
    return len(tasks), na, nb, below


def flaky_tasks(ds: Dataset, run_ids: Iterable[str]) -> tuple[int, int, int]:
    """Over the given runs of one model: (tasks with full credit in every run, tasks with full credit in some but not
    all runs, tasks with full credit in none)."""
    by_run = ds.results_by_run()
    ids = [t.task_id for t in ds.suite_tasks]
    every = some = none = 0
    runs = list(run_ids)
    for t in ids:
        k = sum(1 for rid in runs if full_credit(by_run[rid][t]))
        if k == len(runs):
            every += 1
        elif k == 0:
            none += 1
        else:
            some += 1
    return every, some, none


# == Repository-task evaluation ==


def solved(r: RepoRun) -> bool:
    """A solve is a pass of the repository's tests that is not marked vacuous. The harness marks a pass vacuous when no
    source file changed (the test was already green before the patch), and its own report never counts it."""
    return r.passed and not r.vacuous


def first_runs(runs: Iterable[RepoRun], *, split: str, model: str) -> dict[str, RepoRun]:
    """Earliest run per task for one model and split that actually started the task. A run that errored in sandbox setup
    never attempted the task, so it is skipped here and the next run is the first attempt."""
    out: dict[str, RepoRun] = {}
    mine = (x for x in runs if x.split == split and x.model == model and x.error_class not in HOLDOUT_SCORABLE_ERRORS)
    for r in sorted(mine, key=lambda x: (x.ran_at_utc, x.attempt)):
        out.setdefault(r.task_id, r)
    return out


@dataclass(frozen=True)
class HoldoutRow:
    role: str
    model: str
    tasks: int
    scored: int
    passed: int
    timed_out: int
    verifier_failed: int
    errored: int
    lo: float | None
    hi: float | None
    newest_run: str


def holdout_rows(ds: Dataset) -> list[HoldoutRow]:
    """First attempt per task on the held-out tasks. A task whose runs all errored before it started (sandbox setup) is
    counted as errored and left out of the pass rate; a timeout or a failed verifier counts as not passed."""
    out = []
    for model, role in REPO_MODEL_ROLES:
        every = [r for r in ds.repo_runs if r.split == "holdout" and r.model == model]
        if not every:
            continue
        scored = list(first_runs(ds.repo_runs, split="holdout", model=model).values())
        tasks = {r.task_id for r in every}
        passed = sum(1 for r in scored if solved(r))
        lo = hi = None
        if scored:
            lo, hi = stats.wilson(passed, len(scored))
        out.append(
            HoldoutRow(
                role, model, len(tasks), len(scored), passed, sum(1 for r in scored if r.error_class == "timeout"),
                sum(1 for r in scored if r.error_class == "verifier_failed"), len(tasks) - len(scored), lo, hi,
                max(r.ran_at_utc for r in every),
            )
        )
    return out


@dataclass(frozen=True)
class PairRow:
    a: str
    b: str
    common: int
    only_a: int
    only_b: int
    p: float


def holdout_pairs(ds: Dataset) -> list[PairRow]:
    """Paired comparison of each two arms on the tasks both were scored on (exact McNemar on the discordant tasks)."""
    base = [m for m, _ in REPO_MODEL_ROLES]
    firsts = {m: first_runs(ds.repo_runs, split="holdout", model=m) for m in base}
    out = []
    for i, a in enumerate(base):
        for b in base[i + 1 :]:
            common = sorted(set(firsts[a]) & set(firsts[b]))
            if not common:
                continue
            oa = sum(1 for t in common if solved(firsts[a][t]) and not solved(firsts[b][t]))
            ob = sum(1 for t in common if solved(firsts[b][t]) and not solved(firsts[a][t]))
            out.append(PairRow(a, b, len(common), oa, ob, stats.mcnemar_exact(oa, ob)))
    return out


@dataclass(frozen=True)
class DurationRow:
    role: str
    model: str
    runs: int
    longest_s: float
    recorded_limits_s: tuple[int, ...]


def holdout_durations(ds: Dataset) -> list[DurationRow]:
    """Longest held-out run of each arm (every run that started, any attempt) and the wall-clock limits the records
    state. A limit is recorded only on a run that hit it, so an arm with no timeout has none recorded."""
    out = []
    for model, role in REPO_MODEL_ROLES:
        rs = [r for r in ds.repo_runs if r.split == "holdout" and r.model == model and r.error_class not in HOLDOUT_SCORABLE_ERRORS]
        if rs:
            limits = tuple(sorted({r.wall_budget_s for r in rs if r.error_class == "timeout" and r.wall_budget_s is not None}))
            out.append(DurationRow(role, model, len(rs), max(r.duration_s for r in rs), limits))
    return out


@dataclass(frozen=True)
class Overshoot:
    timeout_shortest_s: float
    timeout_longest_s: float
    longest_other_s: float
    longest_other_role: str
    longest_other_class: str


def holdout_overshoot(ds: Dataset) -> Overshoot | None:
    """Held-out runs that hit a limit last longer than the limit (the records do not say why); the longest run that did
    not time out is reported beside them. ``None`` when no held-out run timed out."""
    roles = dict(REPO_MODEL_ROLES)
    started = [r for r in ds.repo_runs if r.split == "holdout" and r.error_class not in HOLDOUT_SCORABLE_ERRORS]
    timeouts = [r.duration_s for r in started if r.error_class == "timeout"]
    others = [r for r in started if r.error_class != "timeout"]
    if not timeouts or not others:
        return None
    top = max(others, key=lambda r: r.duration_s)
    return Overshoot(min(timeouts), max(timeouts), top.duration_s, roles.get(top.model, top.model), top.error_class)


@dataclass(frozen=True)
class PoolRow:
    group: str
    tasks: int
    passed: int
    lo: float
    hi: float


def teacher_pool(ds: Dataset) -> tuple[list[PoolRow], list[PoolRow]]:
    """The teacher's first attempt on the non-holdout tasks, by task class and by where the task came from."""
    scored = list(first_runs(ds.repo_runs, split="pool", model="qwen3.8:27b").values())

    def table(key: Callable[[RepoRun], str]) -> list[PoolRow]:
        g: dict[str, list[RepoRun]] = defaultdict(list)
        for r in scored:
            g[key(r)].append(r)
        rows = []
        for k, v in sorted(g.items()):
            p = sum(1 for r in v if solved(r))
            lo, hi = stats.wilson(p, len(v))
            rows.append(PoolRow(k, len(v), p, lo, hi))
        return rows

    return table(lambda r: r.task_class), table(lambda r: r.source)


def vacuous_counts(ds: Dataset) -> tuple[int, int]:
    """(runs the harness marked vacuous, how many of those are first attempts that a table here would otherwise have
    counted as passes)."""
    v = [r for r in ds.repo_runs if r.vacuous]
    firsts = {
        id(r)
        for split in ("holdout", "pool")
        for m, _ in REPO_MODEL_ROLES
        for r in first_runs(ds.repo_runs, split=split, model=m).values()
    }
    return len(v), sum(1 for r in v if r.passed and id(r) in firsts)


# == Needle recall ==


@dataclass(frozen=True)
class NiahRow:
    run: NiahRun
    single_found: int
    lo: float
    hi: float
    single_wrong: int
    single_budget_out: int
    single_other: int


def niah_rows(ds: Dataset) -> list[NiahRow]:
    """One row per run. The single-needle misses are split by how they ended, counted from the probe records."""
    out = []
    for r in sorted(ds.niah_runs, key=lambda x: (x.model, x.kv_cache_type, x.num_ctx)):
        singles = [p for p in ds.niah_probes if p.run_id == r.run_id and p.kind == "single"]
        found = sum(1 for p in singles if p.outcome == "found")
        wrong = sum(1 for p in singles if p.outcome == "wrong")
        budget = sum(1 for p in singles if p.outcome == "budget_exhausted")
        lo, hi = stats.wilson(found, len(singles))
        out.append(NiahRow(r, found, lo, hi, wrong, budget, len(singles) - found - wrong - budget))
    return out


@dataclass(frozen=True)
class CacheComparison:
    model: str
    num_ctx: int
    f16_found: int
    q8_found: int
    n: int
    p: float


def niah_cache_comparison(ds: Dataset) -> list[CacheComparison]:
    """Same model and context length, f16 against q8_0 key-value cache: single-needle probes found (Fisher exact)."""
    rows = {(r.run.model, r.run.kv_cache_type, r.run.num_ctx): r for r in niah_rows(ds)}
    out = []
    for (model, kv, ctx), r in sorted(rows.items()):
        other = rows.get((model, "q8_0", ctx))
        if kv != "f16" or other is None:
            continue
        n1, n2 = r.run.single_probes, other.run.single_probes
        p = stats.fisher_exact(r.single_found, n1 - r.single_found, other.single_found, n2 - other.single_found)
        out.append(CacheComparison(model, ctx, r.single_found, other.single_found, n1, p))
    return out


def niah_depth_grid(ds: Dataset, run_id: str) -> dict[float, tuple[int, int]]:
    """Single-needle probes by depth: (found, tried)."""
    grid: dict[float, list[int]] = defaultdict(lambda: [0, 0])
    for p in ds.niah_probes:
        if p.run_id == run_id and p.kind == "single" and p.depth is not None:
            grid[p.depth][1] += 1
            grid[p.depth][0] += 1 if p.outcome == "found" else 0
    return {k: (v[0], v[1]) for k, v in sorted(grid.items())}


# == Weekly answer recall ==


@dataclass(frozen=True)
class RagOutlier:
    timestamp: str
    value: float
    median_others: float
    mad_others: float
    robust_z: float


def rag_outlier(ds: Dataset) -> RagOutlier:
    """The lowest answer-recall value of the weekly series against the median and MAD of the other model-generated rows."""
    rows = [r for r in ds.rag if r.generator != "extractive"]
    low = min(rows, key=lambda r: r.nugget_recall)
    others = [r.nugget_recall for r in rows if r is not low]
    med = stats.median(others)
    mad = stats.median([abs(x - med) for x in others])
    z = (low.nugget_recall - med) / (1.4826 * mad) if mad > 0 else float("-inf")
    return RagOutlier(low.timestamp_utc, low.nugget_recall, med, mad, z)


def rag_epoch_summary(ds: Dataset) -> list[tuple[int, str, str, int, float, float | None, float]]:
    """(epoch, first, last, rows, mean answer recall, sd, mean retrieval ceiling) for model-generated rows, by corpus epoch."""
    g: dict[int, list[RagRow]] = defaultdict(list)
    for r in ds.rag:
        if r.generator != "extractive":
            g[r.corpus_epoch].append(r)
    out = []
    for e, rows in sorted(g.items()):
        vals = [r.nugget_recall for r in rows]
        out.append(
            (e, min(r.timestamp_utc for r in rows)[:10], max(r.timestamp_utc for r in rows)[:10], len(rows),
             stats.mean(vals), stats.sd(vals), stats.mean([r.context_nugget_recall for r in rows]))
        )
    return out
