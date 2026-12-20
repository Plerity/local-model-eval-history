# The tables in this directory

Every file is a UTF-8 CSV with a header row, Unix newlines and no quoted line breaks. `MANIFEST.json` holds the SHA-256
and row count of each file; the loader refuses a file that does not match, and `local-model-eval-history verify`
checks the tables against each other. The tables are derived aggregates: they hold scores, outcome classes and counts.
They hold no prompt (apart from eight reviewed task texts, see `suite_tasks.csv`), no model output, no tool argument,
no verifier output, no patch and no file path.

Times: `started_local` is the local wall-clock time of the machine that ran the suite, with no zone recorded.
`*_utc` columns are UTC.

## suite_runs.csv (86 rows, one per full run of the 106-task suite)

| column | meaning |
|---|---|
| run_id | `model|start minute`; the key the other suite tables use |
| model | the tag the local model server reported; weights and quantisation are not recorded |
| started_local | start time, seconds |
| tasks | 106 in every row (runs with fewer tasks are not in this repository) |
| completed | tasks that finished without a timeout, error or ungrounded retrieval (as recorded) |
| composite, quality, tool_accuracy, speed | the suite's own run aggregates, 0-100: it drops the single best and worst task by composite and averages the rest; speed also drops its lowest eighth. `composite = 0.5 quality + 0.2 speed + 0.3 tool_accuracy` |
| response_guards | `benchmark` for 7 runs of 4 models, every run from 2026-11-06 on, and none earlier: the answer post-processing the harness applies in benchmark sessions was on (it can add reference text to an answer, which the keyword grader then matches; this is from the harness's own configuration and this repository cannot check it). `unrecorded` for the other 79 runs: whether they had it is unknown. The effect on scores was not measured |
| after_harness_fix | 1 when the run started on or after 2026-10-19 06:10 local (see the README) |

## suite_task_results.csv (9,116 rows, 86 runs x 106 tasks)

`run_id`, `task_id`, `quality` (share of the task's keyword criteria found in the answer, 0-100), `tool_accuracy`
(0-100), `speed` (0-100 from wall-clock time against a per-difficulty target), `elapsed_s`, and `outcome`: `ok`,
`timeout` (the per-task wall-clock limit), `error` (a model-server error) or `ungrounded` (a retrieval task that
retrieved no document).

## suite_tasks.csv (106 rows)

`task_id`; `category`; `difficulty`; `n_criteria` (keyword criteria); `n_expected_tools`; `state_dependence` (what outside
state the task needs: `none`, `scratch_files` written by an earlier task of the same run, `repo` (a source tree),
`knowledge_base`, `agent_config`, `business_records`); `depends_on_task` (the task that should have written the scratch
file); `harness_notes` (`;`-separated codes: `criterion_changed_2026-11-02`, `live_ledger_criteria` (the expected
answer is read from a results ledger that changes), `prompt_truncated_before_2026-10-19`,
`tool_accuracy_suffix_defect`); `prompt` (empty except for eight reviewed texts that name nothing internal).

## repo_task_runs.csv (one row per run of the repository-task evaluation)

`ran_at_utc`, `model`, `split` (`holdout` = the 60 held-out tasks, `pool` = every other task), `task_id` (an opaque hash),
`task_class`, `source` (`auto_commit` = mined from a commit made by the platform's own agent pipeline, `authored` =
written for the evaluation, `unrecorded` = runs made before the field existed), `attempt`, `status`, `passed`
(the repository's own tests passed after the patch), `vacuous` (the harness's flag: the tests passed but no source file
changed, so they were already green before the patch; such a pass is not counted as a solve), `error_class` (`none`,
`verifier_failed`, `timeout`, `sandbox_setup` = the run never started, `other`), `wall_budget_s` (for a timeout),
`duration_s`, `verifier_rc`.

## niah_runs.csv (one row per needle-recall run) and niah_probes.csv (one row per probe)

A probe asks for one needle (`single`, at a depth in the filler text) or for ten at once (`multi`). `recall` is the share
of the needle(s) named. `outcome`: `found`, `wrong`, `budget_exhausted`, `truncated`, `partial` (multi only), `error`.
`niah_runs.csv` also holds the harness's own counts (`budget_exhausted`, `truncated`, `errors`, `wrong_answers`);
the README's tables count outcomes from the probe rows instead. In 17 of the 18 runs `wrong_answers` equals the single
probes with outcome `wrong` plus the multi probes with outcome `wrong` or `partial`; in the other run (the 65,536-token run
of the 30B nemotron model) it is 2 against 1, and the reason is not recorded.

## rag_weekly.csv (one row per weekly run)

Answer recall of a fixed set of questions over a corpus, scored by a deterministic matcher. `corpus_fingerprint` is a hash
of the question and answer-fact definitions; `corpus_epoch` numbers its changes in order. `nugget_recall` is the weighted
share of facts the answer supports; `context_nugget_recall` the same for the retrieved text alone (the ceiling for the answer).

## routing_decisions.csv

Three model-routing decisions as recorded in the platform's configuration comments, with the figures (if any) those comments
cite (`cited_values` is empty when a decision states no figure); `local-model-eval-history report --section decisions`
recomputes each cited figure from the run tables.
