from __future__ import annotations

import os
from pathlib import Path
import socket
import subprocess
import sys

import pytest

from conftest import ROOT, rewrite_manifest
from local_model_eval_history import __version__
from local_model_eval_history.cli import main

GOLDEN = ROOT / "tests" / "golden" / "demo.txt"
REGENERATE = "python -m local_model_eval_history demo --replay > tests/golden/demo.txt"


def run(capsys, *argv: str) -> tuple[int, str, str]:
    code = main(list(argv))
    out = capsys.readouterr()
    return code, out.out, out.err


def test_report_exits_zero_and_prints_a_section(capsys):
    code, out, err = run(capsys, "report", "--section", "noise")
    assert code == 0 and "Run-to-run noise" in out and err == ""


def test_report_defaults_to_every_section(capsys):
    code, out, _ = run(capsys, "report")
    assert code == 0 and "== suite ==" in out and "== rag ==" in out


def test_verify_passes_on_the_shipped_tables(capsys):
    code, out, err = run(capsys, "verify")
    assert code == 0 and out == ""
    assert "0 cross-table problem(s)" in err


def test_verify_reports_a_cross_table_problem_with_exit_one(capsys, data_copy):
    path = data_copy / "suite_task_results.csv"
    lines = path.read_text(encoding="utf-8").splitlines()
    cells = lines[1].split(",")
    cells[2] = "1.0" if cells[2] != "1.0" else "2.0"
    lines[1] = ",".join(cells)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    rewrite_manifest(data_copy)
    code, out, err = run(capsys, "verify", "--data", str(data_copy))
    assert code == 1 and "recorded" in out and "problem(s)" in err


def test_report_and_demo_refuse_tables_that_disagree_with_each_other(capsys, data_copy):
    """A table changed together with its manifest hash passes the file check; the cross-table check still stops the report."""
    path = data_copy / "suite_task_results.csv"
    lines = path.read_text(encoding="utf-8").splitlines()
    cells = lines[1].split(",")
    cells[2] = "1.0" if cells[2] != "1.0" else "2.0"
    lines[1] = ",".join(cells)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    rewrite_manifest(data_copy)
    for argv in (["report"], ["demo", "--replay"]):
        code, out, err = run(capsys, *argv, "--data", str(data_copy))
        assert code == 2 and out == ""
        assert "cross-table problem" in err and "Traceback" not in err and err.count("\n") == 1


def test_a_tampered_table_is_exit_two_with_one_line_and_no_traceback(capsys, data_copy):
    path = data_copy / "rag_weekly.csv"
    path.write_text(path.read_text(encoding="utf-8").replace("0.7093", "0.9999", 1), encoding="utf-8")
    code, out, err = run(capsys, "report", "--data", str(data_copy))
    assert code == 2 and out == ""
    assert err.startswith("local-model-eval-history: ") and "hash" in err and "Traceback" not in err
    assert err.count("\n") == 1


def test_a_missing_data_directory_is_exit_two(capsys, tmp_path):
    code, _, err = run(capsys, "report", "--data", str(tmp_path / "nope"))
    assert code == 2 and "data directory not found" in err


def test_demo_needs_replay(capsys):
    code, out, err = run(capsys, "demo")
    assert code == 2 and out == "" and "--replay" in err


@pytest.mark.parametrize("pace", ["-1", "61", "nan"])
def test_demo_refuses_an_unreasonable_pace(capsys, pace):
    code, out, err = run(capsys, "demo", "--replay", "--pace", pace)
    assert code == 2 and out == "" and "--pace" in err


def test_demo_replay_is_deterministic_and_matches_the_golden_file(capsys):
    _, first, _ = run(capsys, "demo", "--replay")
    _, second, _ = run(capsys, "demo", "--replay")
    assert first == second
    assert first == GOLDEN.read_text(encoding="utf-8"), f"the demo changed; if intended: {REGENERATE}"


def test_demo_scene_one_carries_the_post_processing_caveat(capsys, ds):
    """The first scene must not present a leader without saying the top rows are the runs with post-processing on."""
    from local_model_eval_history import analysis as an

    _, out, _ = run(capsys, "demo", "--replay")
    scene1 = out.split("--- 2.")[0]
    assert "--- 1. How did the models score? (after the 2026-10-19 harness fix)" in scene1
    flat = " ".join(scene1.split())
    assert "not established" in flat and "answer post-processing" in flat
    assert "the top two rows' runs record answer post-processing" in flat
    assert "no run before 2026-11-06 records it" in flat
    assert "the only runs" not in flat
    assert "Which model scored best" not in out and "Leader:" not in out
    assert "Highest mean: qwen3.8:27b (1 run)." in out
    # the footnote's claims: every run of the top two rows records the mode, and no run before 2026-11-06 does
    top_two = an.model_rows(ds, after_fix=True)[:2]
    assert all(r.response_guards == "benchmark" for m in top_two for r in m.runs)
    assert all(r.response_guards == "unrecorded" for r in ds.suite_runs if r.started_local[:10] < "2026-11-06")


def test_demo_starts_no_network_connection(monkeypatch, capsys):
    def refuse(*a, **k):
        raise AssertionError("the demo opened a socket")

    monkeypatch.setattr(socket, "socket", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)
    code, out, _ = run(capsys, "demo", "--replay")
    assert code == 0 and "No model is called" in out


def test_an_unknown_section_is_an_argparse_error(capsys):
    with pytest.raises(SystemExit) as e:
        main(["report", "--section", "nothing"])
    assert e.value.code == 2


def test_version(capsys):
    with pytest.raises(SystemExit) as e:
        main(["--version"])
    assert e.value.code == 0
    assert __version__ in capsys.readouterr().out


def _subprocess(*args: str, env_extra: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    env = {k: v for k, v in os.environ.items() if k not in {"LOCAL_MODEL_EVAL_DATA", "PYTHONPATH"}}
    env["PYTHONPATH"] = str(ROOT / "src")
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env.update(env_extra or {})
    return subprocess.run([sys.executable, "-m", "local_model_eval_history", *args], capture_output=True, text=True, timeout=120, env=env, cwd=ROOT)


def test_module_entry_point_runs_the_demo():
    p = _subprocess("demo", "--replay")
    assert p.returncode == 0 and p.stderr == ""
    assert p.stdout == GOLDEN.read_text(encoding="utf-8")


def test_a_closed_output_pipe_ends_quietly_with_status_two(monkeypatch, capsys):
    """A reader that leaves early (`report | head -1`) raises BrokenPipeError on write; the command ends with status 2 and
    no message. The error is injected here because a short output fits in the pipe buffer and never fails."""
    import local_model_eval_history.cli as cli

    def broken(*a, **k):
        raise BrokenPipeError

    monkeypatch.setattr(cli, "render", broken)
    # the handler points file descriptor 1 at the null device; keep the test runner's own descriptor
    saved = os.dup(1)
    try:
        code = main(["report"])
    finally:
        os.dup2(saved, 1)
        os.close(saved)
    assert code == 2
    assert capsys.readouterr().err == ""


def test_an_unlisted_table_in_data_is_reported(data_copy):
    (data_copy / "extra.csv").write_text("a\n1\n", encoding="utf-8")
    from local_model_eval_history.data import check_dataset, load

    assert any("extra.csv" in p and "does not list" in p for p in check_dataset(load(data_copy)))


def test_environment_variable_selects_the_data(tmp_path):
    p = _subprocess("verify", env_extra={"LOCAL_MODEL_EVAL_DATA": str(tmp_path)})
    assert p.returncode == 2 and "data directory not found" in p.stderr


def test_package_imports_only_the_standard_library():
    code = (
        # only what importing the package adds: an interpreter's own start-up hooks (Debian's sitecustomize) are not ours
        "import sys; before = set(sys.modules); import local_model_eval_history.cli, local_model_eval_history.demo; "
        "mods = {m.split('.')[0] for m in set(sys.modules) - before}; "
        "bad = sorted(m for m in mods if m not in sys.stdlib_module_names and m not in {'local_model_eval_history', '__main__'} and not m.startswith('_')); "
        "print(bad)"
    )
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src"), "PYTHONDONTWRITEBYTECODE": "1"}
    p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60, env=env, cwd=Path("/"))
    assert p.returncode == 0, p.stderr
    assert p.stdout.strip() == "[]"
