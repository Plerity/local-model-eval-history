# Security

## Reporting a problem

Please report a suspected vulnerability privately, through this repository's
"Report a vulnerability" button (GitHub private vulnerability reporting), and
not in a public issue.

Do not paste real data into an issue, a pull request or a report. To show a
problem, use a made-up table of the same shape, as the tests do.

## What this tool does and does not do

`local-model-eval-history` reads the CSV files in its `data/` directory (or the
directory you name with `--data` or `LOCAL_MODEL_EVAL_DATA`), checks them
against `MANIFEST.json` and prints tables to the terminal. It writes no file,
opens no network connection, starts no other program and calls no model. It
reads every file it is pointed at into memory, so do not point it at a device
or an endless stream.

The tables are derived aggregates. They hold no prompt (apart from eight
reviewed task texts), model output, tool argument, file path, credential or
personal data. If you find any of those in `data/`, please report it privately.

The hashes in `MANIFEST.json` show that a table has not changed since it was
written; they are not a signature, and anyone who can change a table can change
the manifest too.

## Supported versions

The latest release.
