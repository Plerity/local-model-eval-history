"""Shared fixtures. The tests read the shipped tables; nothing here touches the network or starts a model."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
import shutil
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from local_model_eval_history.data import load  # noqa: E402


@pytest.fixture(scope="session")
def data_dir() -> Path:
    return ROOT / "data"


@pytest.fixture(scope="session")
def ds():
    return load(ROOT / "data")


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def rewrite_manifest(directory: Path) -> None:
    """Recompute the hashes and row counts after a test changed a table, as the extraction would have."""
    manifest = json.loads((directory / "MANIFEST.json").read_text(encoding="utf-8"))
    for name, entry in manifest["files"].items():
        raw = (directory / name).read_bytes()
        entry["sha256"] = "sha256:" + hashlib.sha256(raw).hexdigest()
        entry["rows"] = max(0, len(raw.decode("utf-8").splitlines()) - 1)
    (directory / "MANIFEST.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")


@pytest.fixture
def data_copy(tmp_path: Path, data_dir: Path) -> Path:
    """A private copy of data/ a test may change."""
    dest = tmp_path / "data"
    shutil.copytree(data_dir, dest)
    return dest


def append_rows(directory: Path, name: str, rows: list[dict[str, str]]) -> None:
    path = directory / name
    with path.open(encoding="utf-8", newline="") as fh:
        header = next(csv.reader(fh))
    with path.open("a", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=header, lineterminator="\n")
        w.writerows(rows)
    rewrite_manifest(directory)
