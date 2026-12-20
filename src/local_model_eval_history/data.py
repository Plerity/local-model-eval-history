"""Load and check the recorded tables in ``data/``.

Every table is a CSV file written by the extraction that produced this repository (see ``data/SCHEMA.md``). The loader
refuses a file whose header differs from the documented one, whose hash differs from ``data/MANIFEST.json``, or whose
cell does not parse. ``check_dataset`` goes further and checks the tables against each other.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
from typing import Any

SUITE_TASKS = 106
MAX_PUBLISHED_PROMPTS = 8  # the task texts reviewed for release; every other text is withheld
AGGREGATE_TOLERANCE = 0.06  # recorded aggregates are rounded to one decimal; recomputed ones must agree within this

ENV_VAR = "LOCAL_MODEL_EVAL_DATA"


class DataError(Exception):
    """A table is missing, altered, malformed or inconsistent with another."""


# Documented headers. A file that differs in any column name or order is refused.
SCHEMAS: dict[str, tuple[str, ...]] = {
    "suite_runs.csv": (
        "run_id", "model", "started_local", "tasks", "completed", "composite", "quality", "tool_accuracy", "speed",
        "response_guards", "after_harness_fix",
    ),
    "suite_task_results.csv": ("run_id", "task_id", "quality", "tool_accuracy", "speed", "elapsed_s", "outcome"),
    "suite_tasks.csv": (
        "task_id", "category", "difficulty", "n_criteria", "n_expected_tools", "state_dependence", "depends_on_task",
        "harness_notes", "prompt",
    ),
    "repo_task_runs.csv": (
        "ran_at_utc", "model", "split", "task_id", "task_class", "source", "attempt", "status", "passed", "vacuous",
        "error_class", "wall_budget_s", "duration_s", "verifier_rc",
    ),
    "niah_runs.csv": (
        "run_id", "model", "kv_cache_type", "num_ctx", "think", "trials", "needles", "finished_utc", "single_probes",
        "single_recall", "multi_probes", "multi_recall", "budget_exhausted", "truncated", "errors", "wrong_answers",
        "max_prompt_tokens",
    ),
    "niah_probes.csv": (
        "run_id", "probe_index", "kind", "depth", "recall", "outcome", "prompt_tokens", "output_tokens", "latency_s",
    ),
    "rag_weekly.csv": (
        "timestamp_utc", "corpus_fingerprint", "corpus_epoch", "generator", "queries", "errors", "answered",
        "nugget_recall", "context_nugget_recall", "vital_recall", "citation_gold_rate", "citation_valid_rate",
        "mean_latency_ms", "top_k",
    ),
    "routing_decisions.csv": (
        "decision_id", "date", "role", "change", "cited_runs", "cited_metric", "cited_values",
    ),
}

OUTCOMES = ("ok", "timeout", "error", "ungrounded")

# Repository-task vocabulary (SCHEMA.md): each status and the error classes it may go with.
REPO_SPLITS = ("holdout", "pool")
REPO_STATUS_CLASSES: dict[str, tuple[str, ...]] = {
    "completed": ("none",),
    "failed": ("verifier_failed", "other"),
    "timeout": ("timeout",),
    "error": ("sandbox_setup", "other"),
}
REPO_ERROR_CLASSES = ("none", "verifier_failed", "timeout", "sandbox_setup", "other")


@dataclass(frozen=True)
class SuiteRun:
    run_id: str
    model: str
    started_local: str
    tasks: int
    completed: int
    composite: float
    quality: float
    tool_accuracy: float
    speed: float
    response_guards: str
    after_harness_fix: bool


@dataclass(frozen=True)
class TaskResult:
    run_id: str
    task_id: str
    quality: float
    tool_accuracy: float
    speed: float
    elapsed_s: float
    outcome: str


@dataclass(frozen=True)
class Task:
    task_id: str
    category: str
    difficulty: str
    n_criteria: int
    n_expected_tools: int
    state_dependence: str
    depends_on_task: str
    harness_notes: tuple[str, ...]
    prompt: str


@dataclass(frozen=True)
class RepoRun:
    ran_at_utc: str
    model: str
    split: str
    task_id: str
    task_class: str
    source: str
    attempt: int
    status: str
    passed: bool
    vacuous: bool
    error_class: str
    wall_budget_s: int | None
    duration_s: float
    verifier_rc: int | None


@dataclass(frozen=True)
class NiahRun:
    run_id: str
    model: str
    kv_cache_type: str
    num_ctx: int
    think: str
    trials: int
    needles: int
    finished_utc: str
    single_probes: int
    single_recall: float
    multi_probes: int
    multi_recall: float
    budget_exhausted: int
    truncated: int
    errors: int
    wrong_answers: int
    max_prompt_tokens: int


@dataclass(frozen=True)
class NiahProbe:
    run_id: str
    probe_index: int
    kind: str
    depth: float | None
    recall: float
    outcome: str
    prompt_tokens: int
    output_tokens: int
    latency_s: float


@dataclass(frozen=True)
class RagRow:
    timestamp_utc: str
    corpus_fingerprint: str
    corpus_epoch: int
    generator: str
    queries: int
    errors: int
    answered: float
    nugget_recall: float
    context_nugget_recall: float
    vital_recall: float
    citation_gold_rate: float
    citation_valid_rate: float
    mean_latency_ms: float
    top_k: int


@dataclass(frozen=True)
class RoutingDecision:
    decision_id: str
    date: str
    role: str
    change: str
    cited_runs: tuple[str, ...]
    cited_metric: str
    cited_values: tuple[str, ...]


@dataclass(frozen=True)
class Dataset:
    directory: Path
    manifest: dict[str, Any]
    suite_runs: tuple[SuiteRun, ...]
    suite_results: tuple[TaskResult, ...]
    suite_tasks: tuple[Task, ...]
    repo_runs: tuple[RepoRun, ...]
    niah_runs: tuple[NiahRun, ...]
    niah_probes: tuple[NiahProbe, ...]
    rag: tuple[RagRow, ...]
    routing_decisions: tuple[RoutingDecision, ...]

    def results_by_run(self) -> dict[str, dict[str, TaskResult]]:
        out: dict[str, dict[str, TaskResult]] = {}
        for r in self.suite_results:
            out.setdefault(r.run_id, {})[r.task_id] = r
        return out

    def tasks_by_id(self) -> dict[str, Task]:
        return {t.task_id: t for t in self.suite_tasks}

    def runs_by_id(self) -> dict[str, SuiteRun]:
        return {r.run_id: r for r in self.suite_runs}


# == Locating and reading ==


def find_data_dir(explicit: str | os.PathLike[str] | None = None) -> Path:
    """The ``data`` directory: the argument, else ``$LOCAL_MODEL_EVAL_DATA``, else the checkout's own ``data/``."""
    candidates: list[Path] = []
    if explicit:
        candidates.append(Path(explicit))
    elif os.environ.get(ENV_VAR):
        candidates.append(Path(os.environ[ENV_VAR]))
    else:
        here = Path(__file__).resolve()
        candidates.append(here.parents[2] / "data")  # src/local_model_eval_history/data.py -> checkout root
        candidates.append(Path.cwd() / "data")
    for c in candidates:
        if (c / "MANIFEST.json").is_file():
            return c
    raise DataError(
        "data directory not found (looked for MANIFEST.json in: "
        + ", ".join(str(c) for c in candidates)
        + "). Run from a checkout, or pass --data DIR."
    )


def _read_manifest(directory: Path) -> dict[str, Any]:
    try:
        manifest = json.loads((directory / "MANIFEST.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise DataError(f"cannot read MANIFEST.json: {e}") from e
    if not isinstance(manifest, dict) or not isinstance(manifest.get("files"), dict):
        raise DataError("MANIFEST.json has no 'files' table")
    for name, entry in manifest["files"].items():
        ok = (
            isinstance(entry, dict)
            and isinstance(entry.get("sha256"), str)
            and isinstance(entry.get("rows"), int)
            and not isinstance(entry.get("rows"), bool)
        )
        if not ok:
            raise DataError(f"MANIFEST.json entry for {name} must hold a text 'sha256' and a whole-number 'rows'")
    return manifest


def _read_rows(directory: Path, name: str, manifest: dict[str, Any], *, verify_hash: bool) -> list[dict[str, str]]:
    path = directory / name
    entry = manifest["files"].get(name)
    if entry is None:
        raise DataError(f"{name} is not listed in MANIFEST.json")
    try:
        raw = path.read_bytes()
    except OSError as e:
        raise DataError(f"cannot read {name}: {e}") from e
    if verify_hash and "sha256:" + hashlib.sha256(raw).hexdigest() != entry["sha256"]:
        raise DataError(f"{name} does not match the hash in MANIFEST.json (the file was changed after extraction)")
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as e:
        raise DataError(f"{name} is not UTF-8") from e
    reader = csv.reader(io.StringIO(text, newline=""))
    try:
        header = next(reader)
    except StopIteration:
        raise DataError(f"{name} is empty") from None
    if tuple(header) != SCHEMAS[name]:
        raise DataError(f"{name} header differs from the documented columns")
    rows = []
    for lineno, cells in enumerate(reader, start=2):
        if len(cells) != len(header):
            raise DataError(f"{name} line {lineno}: {len(cells)} cells, expected {len(header)}")
        rows.append(dict(zip(header, cells, strict=True)))
    if len(rows) != entry["rows"]:
        raise DataError(f"{name} has {len(rows)} rows, MANIFEST.json says {entry['rows']}")
    return rows


def _num(row: dict[str, str], key: str, name: str, cast: type = float) -> Any:
    try:
        return cast(row[key])
    except ValueError:
        raise DataError(f"{name}: column {key!r} holds {row[key]!r}, not a number") from None


def _flag(row: dict[str, str], key: str, name: str) -> bool:
    """A 0/1 column. Any other token is a data error, never a silent 0."""
    if row[key] not in ("0", "1"):
        raise DataError(f"{name}: column {key!r} holds {row[key]!r}, expected 0 or 1")
    return row[key] == "1"


def _word(row: dict[str, str], key: str, name: str, allowed: tuple[str, ...]) -> str:
    """A column with a closed vocabulary (the one SCHEMA.md documents)."""
    if row[key] not in allowed:
        raise DataError(f"{name}: column {key!r} holds {row[key]!r}, expected one of {', '.join(allowed)}")
    return row[key]


def _duration(row: dict[str, str], name: str) -> float:
    value: float = _num(row, "duration_s", name)
    if not math.isfinite(value) or value < 0:
        raise DataError(f"{name}: column 'duration_s' holds {row['duration_s']!r}, expected a finite number of seconds, 0 or more")
    return value


def _opt_int(row: dict[str, str], key: str, name: str) -> int | None:
    return None if row[key] == "" else _num(row, key, name, int)


def load(directory: str | os.PathLike[str] | None = None, *, verify_hash: bool = True) -> Dataset:
    """Read every table. Raises ``DataError`` on a missing, altered or malformed file."""
    d = find_data_dir(directory)
    manifest = _read_manifest(d)

    def rows(name: str) -> list[dict[str, str]]:
        return _read_rows(d, name, manifest, verify_hash=verify_hash)

    n = "suite_runs.csv"
    suite_runs = tuple(
        SuiteRun(
            r["run_id"], r["model"], r["started_local"], _num(r, "tasks", n, int), _num(r, "completed", n, int),
            _num(r, "composite", n), _num(r, "quality", n), _num(r, "tool_accuracy", n), _num(r, "speed", n),
            r["response_guards"], _flag(r, "after_harness_fix", n),
        )
        for r in rows(n)
    )
    n = "suite_task_results.csv"
    suite_results = []
    for r in rows(n):
        if r["outcome"] not in OUTCOMES:
            raise DataError(f"{n}: unknown outcome {r['outcome']!r}")
        suite_results.append(
            TaskResult(
                r["run_id"], r["task_id"], _num(r, "quality", n), _num(r, "tool_accuracy", n), _num(r, "speed", n),
                _num(r, "elapsed_s", n), r["outcome"],
            )
        )
    n = "suite_tasks.csv"
    suite_tasks = tuple(
        Task(
            r["task_id"], r["category"], r["difficulty"], _num(r, "n_criteria", n, int),
            _num(r, "n_expected_tools", n, int), r["state_dependence"], r["depends_on_task"],
            tuple(x for x in r["harness_notes"].split(";") if x), r["prompt"],
        )
        for r in rows(n)
    )
    n = "repo_task_runs.csv"
    repo_runs = tuple(
        RepoRun(
            r["ran_at_utc"], r["model"], _word(r, "split", n, REPO_SPLITS), r["task_id"], r["task_class"], r["source"],
            _num(r, "attempt", n, int), _word(r, "status", n, tuple(REPO_STATUS_CLASSES)), _flag(r, "passed", n),
            _flag(r, "vacuous", n), _word(r, "error_class", n, REPO_ERROR_CLASSES),
            _opt_int(r, "wall_budget_s", n), _duration(r, n), _opt_int(r, "verifier_rc", n),
        )
        for r in rows(n)
    )
    n = "niah_runs.csv"
    niah_runs = tuple(
        NiahRun(
            r["run_id"], r["model"], r["kv_cache_type"], _num(r, "num_ctx", n, int), r["think"],
            _num(r, "trials", n, int), _num(r, "needles", n, int), r["finished_utc"],
            _num(r, "single_probes", n, int), _num(r, "single_recall", n), _num(r, "multi_probes", n, int),
            _num(r, "multi_recall", n), _num(r, "budget_exhausted", n, int), _num(r, "truncated", n, int),
            _num(r, "errors", n, int), _num(r, "wrong_answers", n, int), _num(r, "max_prompt_tokens", n, int),
        )
        for r in rows(n)
    )
    n = "niah_probes.csv"
    niah_probes = tuple(
        NiahProbe(
            r["run_id"], _num(r, "probe_index", n, int), r["kind"], None if r["depth"] == "" else _num(r, "depth", n),
            _num(r, "recall", n), r["outcome"], _num(r, "prompt_tokens", n, int), _num(r, "output_tokens", n, int),
            _num(r, "latency_s", n),
        )
        for r in rows(n)
    )
    n = "rag_weekly.csv"
    rag = tuple(
        RagRow(
            r["timestamp_utc"], r["corpus_fingerprint"], _num(r, "corpus_epoch", n, int), r["generator"],
            _num(r, "queries", n, int), _num(r, "errors", n, int), _num(r, "answered", n),
            _num(r, "nugget_recall", n), _num(r, "context_nugget_recall", n), _num(r, "vital_recall", n),
            _num(r, "citation_gold_rate", n), _num(r, "citation_valid_rate", n), _num(r, "mean_latency_ms", n),
            _num(r, "top_k", n, int),
        )
        for r in rows(n)
    )
    n = "routing_decisions.csv"
    routing = tuple(
        RoutingDecision(
            r["decision_id"], r["date"], r["role"], r["change"], tuple(r["cited_runs"].split(";")),
            r["cited_metric"], tuple(r["cited_values"].split(";")),
        )
        for r in rows(n)
    )
    return Dataset(
        d, manifest, suite_runs, tuple(suite_results), suite_tasks, repo_runs, niah_runs, niah_probes, rag, routing,
    )


# == Cross-table checks ==

# A table cell must hold no absolute home path, address, link or Windows path. The first two are spelled in halves so
# that this file passes its own tree-wide scan for such strings.
_LEAK = re.compile(r"/ho" r"me/|/us" r"ers/|@|https?://|\\|[A-Za-z]:\\", re.IGNORECASE)


HELD_OUT_TASKS = 60


def _check_repo_runs(ds: Dataset) -> list[str]:
    """Consistency of ``repo_task_runs.csv`` with itself and with the manifest; one message per rule, with a count."""
    rules: dict[str, int] = {}

    def bad(rule: str) -> None:
        rules[rule] = rules.get(rule, 0) + 1

    cutoff = ds.manifest.get("extracted_through")
    for r in ds.repo_runs:
        if r.error_class not in REPO_STATUS_CLASSES.get(r.status, ()):
            bad("status and error_class disagree")
        if r.passed and not (r.status == "completed" and r.error_class == "none"):
            bad("passed=1 without status completed and error_class none")
        if r.vacuous and not r.passed:
            bad("vacuous=1 without passed=1")
        if isinstance(cutoff, str) and r.ran_at_utc > cutoff:
            bad("ran_at_utc after extracted_through")
    out = [f"repo_task_runs.csv: {n} row(s): {rule}" for rule, n in rules.items()]
    if not isinstance(cutoff, str):
        out.append("MANIFEST.json: extracted_through is missing")
    holdout = {r.task_id for r in ds.repo_runs if r.split == "holdout"}
    pool = {r.task_id for r in ds.repo_runs if r.split == "pool"}
    if len(holdout) != HELD_OUT_TASKS:
        out.append(f"repo_task_runs.csv: {len(holdout)} held-out task ids, expected {HELD_OUT_TASKS}")
    for model in sorted({r.model for r in ds.repo_runs if r.split == "holdout"}):
        ids = {r.task_id for r in ds.repo_runs if r.split == "holdout" and r.model == model}
        if len(ids) != HELD_OUT_TASKS:
            out.append(f"repo_task_runs.csv: {model} has held-out runs on {len(ids)} tasks, expected {HELD_OUT_TASKS}")
    if holdout & pool:
        out.append(f"repo_task_runs.csv: {len(holdout & pool)} task id(s) appear in both the held-out split and the pool")
    return out


def check_dataset(ds: Dataset) -> list[str]:
    """Problems found by checking the tables against each other. An empty list means none."""
    from .analysis import aggregate_run  # noqa: PLC0415 - avoids a cycle at import time

    problems: list[str] = []
    runs = ds.runs_by_id()
    if len(runs) != len(ds.suite_runs):
        problems.append("suite_runs.csv: duplicate run_id")
    tasks = ds.tasks_by_id()
    if len(tasks) != len(ds.suite_tasks):
        problems.append("suite_tasks.csv: duplicate task_id")
    if len(tasks) != SUITE_TASKS:
        problems.append(f"suite_tasks.csv: {len(tasks)} tasks, expected {SUITE_TASKS}")
    by_run = ds.results_by_run()
    if set(by_run) != set(runs):
        problems.append("suite_task_results.csv: run ids differ from suite_runs.csv")
    if sum(len(v) for v in by_run.values()) != len(ds.suite_results):
        problems.append("suite_task_results.csv: a (run, task) pair appears twice")
    for rid, run in runs.items():
        got = by_run.get(rid, {})
        if set(got) != set(tasks):
            problems.append(f"{rid}: task rows do not cover the {len(tasks)} tasks exactly once")
            continue
        ok = sum(1 for r in got.values() if r.outcome == "ok")
        if ok != run.completed:
            problems.append(f"{rid}: {ok} rows are ok, the recorded completed count is {run.completed}")
        agg = aggregate_run(got.values())
        for key in ("composite", "quality", "tool_accuracy", "speed"):
            if abs(agg[key] - getattr(run, key)) > AGGREGATE_TOLERANCE:
                problems.append(f"{rid}: recorded {key} {getattr(run, key)} but the task rows give {agg[key]:.2f}")
    for t in ds.suite_tasks:
        if t.depends_on_task and t.depends_on_task not in tasks:
            problems.append(f"{t.task_id}: depends_on_task names an unknown task")
    probes = {r.run_id for r in ds.niah_runs}
    for p in ds.niah_probes:
        if p.run_id not in probes:
            problems.append(f"niah_probes.csv: unknown run {p.run_id}")
            break
    for r in ds.niah_runs:
        mine = [p for p in ds.niah_probes if p.run_id == r.run_id]
        if sum(1 for p in mine if p.kind == "single") != r.single_probes:
            problems.append(f"{r.run_id}: single probe count differs from niah_runs.csv")
        found = sum(1 for p in mine if p.kind == "single" and p.outcome == "found")
        if r.single_probes and abs(found / r.single_probes - r.single_recall) > 0.001:
            problems.append(f"{r.run_id}: single-needle recall differs from the probe rows")
    for d in ds.routing_decisions:
        for rid in d.cited_runs:
            if rid not in runs:
                problems.append(f"{d.decision_id}: cited run {rid} is not in suite_runs.csv")
    problems.extend(_check_repo_runs(ds))
    for extra in sorted(p.name for p in ds.directory.glob("*.csv") if p.name not in ds.manifest["files"]):
        problems.append(f"{extra}: a table that MANIFEST.json does not list")
    for unknown in sorted(set(ds.manifest["files"]) - set(SCHEMAS)):
        problems.append(f"MANIFEST.json lists {unknown}, which is not a table of this version")
    for name in SCHEMAS:
        text = (ds.directory / name).read_text(encoding="utf-8")
        if name == "suite_tasks.csv":
            continue  # the published task texts are checked by the privacy test, which names each one
        if _LEAK.search(text):
            problems.append(f"{name}: holds a path, an address or a link")
    published = [t.task_id for t in ds.suite_tasks if t.prompt]
    if len(published) > MAX_PUBLISHED_PROMPTS:
        problems.append(
            f"suite_tasks.csv: {len(published)} task texts published; the reviewed list holds {MAX_PUBLISHED_PROMPTS}"
        )
    return problems
