# Changelog

## 0.1.1

A test fix; the data, the tables and what every command does are unchanged (`--version` and the demo's first line now
say 0.1.1). `tests/test_privacy.py` scanned every file under the repository folder, including the `.venv` that the
README's install steps create there, so a clone set up as the README says failed one test on the virtual environment's
own paths. The scan now skips a virtual environment, build output or install record at the top of the clone
(`.venv`, `venv`, `.tox`, `.nox`, `build`, `dist`, `*.egg-info`, `src/*.egg-info`) and caches anywhere; a folder with
one of those names further down is still scanned. The standard-library-only test judged every
module loaded in the interpreter, so on Ubuntu's own Python 3.14, which loads a `sitecustomize` start-up hook, it
failed; it now judges only the modules that importing the package adds. `KNOWN_ISSUES.md` is unchanged apart from its
version.

## 0.1.0

First public release: derived tables from recorded evaluations of local open-weight models (a 106-task agent suite, a
repository-task evaluation, long-context needle recall and a weekly answer-recall series), a
command that prints them, estimates run-to-run noise and recomputes the figures two routing decisions cited, a
`verify` command, a replay demo, and an offline test suite. See `KNOWN_ISSUES.md`.
