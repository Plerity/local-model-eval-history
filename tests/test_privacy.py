"""What the tables may hold. Closed vocabularies for every categorical column and shape checks for the rest, so a new
kind of cell (a path, an address, free text) fails here rather than being matched against a list of words."""

from __future__ import annotations

import ipaddress
from pathlib import Path
import re

from conftest import ROOT, read_csv

CELL_SHAPES = {
    "run_id": re.compile(r"^[a-z0-9][a-z0-9.:_-]*(\|[A-Za-z0-9_:.-]+)+$"),
    "task_id": re.compile(r"^([a-z]{2,3}-\d{2}|rt_[0-9a-f]{12})$"),
    "model": re.compile(r"^[a-z0-9][a-z0-9.:_-]*$"),
    "started_local": re.compile(r"^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d$"),
    "ran_at_utc": re.compile(r"^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ$"),
    "timestamp_utc": re.compile(r"^\d{4}-\d\d-\d\dT\d\d:\d\d$"),
    "corpus_fingerprint": re.compile(r"^[0-9a-f]{16}$"),
    "generator": re.compile(r"^(extractive|ollama:[a-z0-9.:_-]+)$"),
}
VOCAB = {
    "suite_task_results.csv": {"outcome": {"ok", "timeout", "error", "ungrounded"}},
    "suite_runs.csv": {"response_guards": {"benchmark", "unrecorded"}, "after_harness_fix": {"0", "1"}},
    "suite_tasks.csv": {
        "difficulty": {"easy", "medium", "hard"},
        "state_dependence": {"none", "scratch_files", "repo", "knowledge_base", "agent_config", "business_records"},
        "harness_notes": {
            "",
            "criterion_changed_2026-11-02",
            "live_ledger_criteria",
            "prompt_truncated_before_2026-10-19",
            "tool_accuracy_suffix_defect;prompt_truncated_before_2026-10-19",
        },
    },
    "repo_task_runs.csv": {
        "split": {"holdout", "pool"},
        "task_class": {"single_file_fix", "multi_file_fix", "docstring_docs", "lint_type_fix"},
        "source": {"auto_commit", "authored", "unrecorded"},
        "status": {"completed", "failed", "timeout", "error"},
        "error_class": {"none", "verifier_failed", "timeout", "sandbox_setup", "other"},
        "passed": {"0", "1"},
        "vacuous": {"0", "1"},
    },
    "niah_probes.csv": {"outcome": {"found", "wrong", "budget_exhausted", "truncated", "partial", "error"}, "kind": {"single", "multi"}},
    "niah_runs.csv": {"kv_cache_type": {"f16", "q8_0", "q8_0_nothink"}, "think": {"medium", "off"}},
}
SUITE_CATEGORIES_MAX = 21
EXAMPLE_URL_OK = ("https://github.com/Plerity/local-model-eval-history", "http://www.apache.org/licenses/", "https://www.apache.org/licenses/")


def test_closed_vocabularies(data_dir):
    for name, cols in VOCAB.items():
        rows = read_csv(data_dir / name)
        for col, allowed in cols.items():
            seen = {r[col] for r in rows}
            assert seen <= allowed, f"{name}.{col}: unexpected {sorted(seen - allowed)}"


def test_identifier_columns_have_the_expected_shape(data_dir):
    for path in sorted(data_dir.glob("*.csv")):
        for row in read_csv(path):
            for col, pat in CELL_SHAPES.items():
                if col in row and row[col]:
                    assert pat.match(row[col]), f"{path.name}.{col}: {row[col]!r}"


def test_categories_are_a_short_closed_list(data_dir):
    cats = {r["category"] for r in read_csv(data_dir / "suite_tasks.csv")}
    assert len(cats) <= SUITE_CATEGORIES_MAX
    assert all(re.fullmatch(r"[a-z_]+", c) for c in cats)


def test_withheld_tasks_carry_no_text(data_dir):
    rows = read_csv(data_dir / "suite_tasks.csv")
    with_text = [r for r in rows if r["prompt"]]
    assert len(with_text) == 8
    for r in with_text:
        assert "/" not in r["prompt"].replace("nonexistent/path/file.py", "")  # the one relative path is the test input
        assert len(r["prompt"]) < 200
    assert all(r["prompt"] == "" for r in rows if r not in with_text)


def test_decision_text_columns_are_short_plain_sentences(data_dir):
    for r in read_csv(data_dir / "routing_decisions.csv"):
        for c in ("role", "change"):
            assert len(r[c]) < 260
            assert not re.search(r"[/\\@]|https?:", r[c]), c


def _all_text_files() -> list[Path]:
    # The repository's own files only: not a virtual environment, build output or install record made at the top of
    # the clone (the README creates .venv there; `pip install -e` writes src/*.egg-info). Matched on the path inside the
    # repository, so a clone under a folder named like one of these is still scanned, and so is a folder of that name
    # anywhere below the top.
    anywhere = {".git", "__pycache__", ".pytest_cache", ".mypy_cache"}
    top_only = {".venv", "venv", ".tox", ".nox", "build", "dist"}

    def ours(p: Path) -> bool:
        parts = p.relative_to(ROOT).parts
        if set(parts) & anywhere or parts[0] in top_only or parts[0].endswith(".egg-info"):
            return False
        return not (len(parts) > 2 and parts[0] == "src" and parts[1].endswith(".egg-info"))

    return [p for p in ROOT.rglob("*") if p.is_file() and ours(p) and p.suffix in {".py", ".md", ".csv", ".json", ".toml", ".yml", ".txt", ""}]


def test_no_home_path_address_or_key_shape_anywhere_in_the_tree():
    email = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
    ipv4 = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")
    key_shapes = re.compile(r"(AKIA[0-9A-Z]{16}|sk-[A-Za-z0-9]{20,}|ghp_[A-Za-z0-9]{20,}|-----BEGIN [A-Z ]*PRIVATE KEY-----|xox[abp]-)")
    for p in _all_text_files():
        if p.name == "LICENSE":
            continue
        text = p.read_text(encoding="utf-8")
        rel = p.relative_to(ROOT)
        assert "/ho" + "me/" not in text and "/Us" + "ers/" not in text, rel
        assert not key_shapes.search(text), rel
        for e in email.findall(text):
            assert e.lower().endswith(("example.com", "example.org", "example.net")), (rel, "address")
        for ip in ipv4.findall(text):
            try:
                ipaddress.IPv4Address(ip)
            except ValueError:
                continue
            raise AssertionError((rel, "address-shaped number"))
        for url in re.findall(r"https?://[^\s)>\"'`]+", text):
            assert url.startswith(EXAMPLE_URL_OK) or "github.com/Plerity/local-model-eval-history" in url or "docs.python.org" in url, (rel, url)
