# local-model-eval-history

Recorded evaluations of local open-weight models, September to December 2026, from one platform's agent work, and the
code that turns the records into tables, estimates their run-to-run noise and re-checks the routing decisions they
drove. Python 3.11+, standard library only, no network, no model is called.

## Results

The lead table: 73 full runs of a 106-task agent suite, graded by code, the first on 2026-10-22 and the last on
2026-11-09, one row per local model. Model ids are the tags the local model server reported; the exact weights and
quantisation were not recorded. Every table in this README is the output of `local-model-eval-history report`, pasted
unchanged (a test
compares them).

<!-- report:suite -->
```text
Suite of 106 tasks, full runs after the 2026-10-19 harness fix: 73 runs, 17 models.
model                         runs    last run  no-speed    min-max  composite  quality  tool acc  timeouts/run
----------------------------  ----  ----------  --------  ---------  ---------  -------  --------  ------------
qwen3.8:27b                      1  2026-11-09      96.6  96.6-96.6       97.3     96.2      97.3           0.0
qwen3.6:35b                      2  2026-11-07      96.5  96.2-96.8       97.2     96.3      96.8           0.0
gpt-oss:120b                     5  2026-10-31      95.6  94.9-96.3       96.5     95.3      96.1           0.2
nemotron-3.5-lightning:30b       2  2026-10-23      95.4  95.4-95.4       96.3     94.6      96.8           1.5
qwen2.5:14b                      6  2026-11-04      94.9  93.7-96.2       95.9     93.6      97.0           0.0
qwen3-coder:30b                 12  2026-11-05      94.7  93.5-96.4       95.8     93.5      96.7           0.2
gemma4:26b                       7  2026-11-04      93.8  91.8-95.3       95.1     92.0      96.9           0.3
qwen3:32b                        6  2026-11-04      93.7  92.7-95.0       95.0     92.0      96.7           1.0
gemma4:31b-it-qat                2  2026-11-09      93.4  93.2-93.6       94.8     91.7      96.2           1.0
nemotron-3-nano:30b-a3b-fp16     5  2026-11-04      90.7  82.5-94.8       92.0     88.6      94.2           5.6
qwen2.5-coder:32b                6  2026-11-04      90.3  89.1-91.4       92.3     87.2      95.6           1.3
muse-glimmer:30b                 2  2026-11-07      89.8  89.0-90.7       91.5     86.4      95.5          11.0
gemma3:27b                       6  2026-11-04      86.1  84.2-86.8       88.9     82.5      92.0           1.5
qwq:32b                          1  2026-10-22      81.6  81.6-81.6       85.1     76.4      90.3           9.0
qwen3-vl:32b                     7  2026-11-04      79.3  75.5-83.3       81.0     70.6      93.8          24.1
llama4:scout                     2  2026-10-29      72.8  72.8-72.9       78.2     80.5      60.1           1.0
deepseek-r1:70b                  1  2026-10-23      44.7  44.7-44.7       55.8     66.3       8.7           4.0
no-speed = (5 quality + 3 tool accuracy) / 8 per run, then the mean over the model's runs (min-max over runs).
composite, quality and tool acc are the suite's recorded run aggregates, averaged over runs; the composite
holds a speed term (wall-clock seconds on a shared GPU). A timed-out task counts as not completed.
Differences smaller than the run-to-run noise (section noise) do not rank models.

Full runs before the harness fix (11 prompt-dependent tasks were scored on a truncated prompt; not
comparable with the table above):
model              runs   first run  no-speed  composite min-max
-----------------  ----  ----------  --------  -----------------
qwen3.8:27b           4  2026-09-11      93.0          92.0-96.3
qwen3:32b             1  2026-10-18      92.5          94.0-94.0
qwen2.5-coder:32b     1  2026-10-18      91.5          93.2-93.2
qwen2.5:72b           1  2026-10-18      85.5          87.7-87.7
qwen3:8b              3  2026-09-21      83.5          86.3-87.5
gemma4:e4b-it-qat     3  2026-09-26      76.9          80.8-82.3
```

How to read it, with the caveats that belong beside the figures:

* **Speed is not in the no-speed score on purpose.** The suite's composite holds a speed term that is wall-clock time
  on a GPU shared with other work, so it measures the queue as much as the model. A task that hit its wall-clock limit
  counts as not completed, so a slow model also loses quality points to the clock (see timeouts per run).
* **The order is partly noise.** One model's run-to-run standard deviation is about 1.7 points, and several of the top
  rows cannot be told apart (section "Is the order real?").
* **The suite is a moving target.** Some tasks read the platform's own source tree or knowledge base, which changed
  during the eight weeks; two tasks read a live results ledger; a grader and a harness defect were fixed in the middle
  of the period (section "The grader"). The runs before the 2026-10-19 harness fix are listed apart for that reason.
* **Seven runs use answer post-processing; the other 79 do not record it, and the two top rows are among the seven.**
  The `response_guards` column of `data/suite_runs.csv` reads `benchmark` for 7 runs of 4 models (qwen3.8:27b,
  qwen3.6:35b, gemma4:31b-it-qat and muse-glimmer:30b, all from 2026-11-06 on) and `unrecorded` for the other 79 runs.
  `benchmark` means the post-processing the harness applies in benchmark sessions was on; it can add reference text to
  an answer, and the keyword grader then matches that text (from the harness's own configuration; this repository
  cannot check it). Every run from 2026-11-06 on records `benchmark` and none earlier does. Whether the 79 earlier
  runs
  had it is unknown, and its effect on scores was not measured. The two top rows of the lead table (the leader's
  single run and qwen3.6:35b's two
  runs) are exactly runs with the mode on, so their lead over the other rows is **not established**.
* **This is one harness on one platform's tasks, and its answer post-processing changed during the period.** It says
  how these models did on these 106 tasks under this scoring, not how good the models are.

## What it is

The repository holds derived tables from recorded runs: a 106-task agent suite, a repository-task evaluation graded by
the repository's own tests, a long-context needle test, and a weekly answer-recall series on a fingerprinted corpus. A
command prints each
table, estimates run-to-run noise, and recomputes the figures that two model-routing decisions cited and checks a
third against the tables. The records
were written by the platform's own evaluation code; this repository only reads them, and it cannot re-run them (see
"What this does not do").

## Quick start

From a checkout (the package is not on PyPI):

```bash
git clone https://github.com/Plerity/local-model-eval-history
cd local-model-eval-history
python -m venv .venv && . .venv/bin/activate
pip install -e '.[test]'

local-model-eval-history demo --replay          # a short walk through the results
local-model-eval-history report                 # every table in this README
local-model-eval-history report --section noise
local-model-eval-history verify                 # hashes and cross-table checks
python -m pytest tests/
```

There is no live mode: `demo` needs `--replay` and refuses to run without it, because there is nothing to run live.
`demo --replay --pace 8` pauses eight seconds between scenes, for a screen recording; the text is the same.
The tables are read from `data/` (see `data/SCHEMA.md`); `--data DIR` or `LOCAL_MODEL_EVAL_DATA` points elsewhere.
Exit status: 0 on success, 1 when `verify` finds a problem, 2 for a usage or data error (a data error is one line on
standard error, with no traceback).

## How the evaluation is scored

Each family is graded by code, with no language-model judge.

* **The 106-task suite.** A model works in a tool-using loop on a task; `quality` is the share of the task's keyword
  criteria found in its final answer (or in files it wrote), `tool accuracy` the share of the expected tool calls it
  made, `speed` a 0-100 score of elapsed time against a per-difficulty target. A retrieval task that retrieved nothing
  is `ungrounded` and scores 0. The run aggregates drop the single best and worst task by composite, which this
  repository recomputes from the task rows for all 86 runs (`verify` fails if one differs by more than 0.06).
  The **no-speed score** is `(5 quality + 3 tool accuracy) / 8`, the same two terms with their composite weights.
* **Repository tasks.** A model gets a task mined from a repository commit and must get the repository's own test
  command to pass; a pass with no source change is marked vacuous and not counted. The first attempt per task counts.
  A run that errors in sandbox setup never started the task and is reported apart from failures.
* **Needle recall.** Ten synthetic codes are planted in documentation filler of a stated length. A single-needle probe
  asks for one code at one of ten depths, a multi-needle probe for all ten. Scored by exact match.
* **Weekly answer recall.** Twenty-four fixed questions, each with a list of facts an answer should contain, matched
  deterministically; the same match over the retrieved text alone gives the ceiling for the answer.
* **Rounding.** The stored run aggregates are the suite's own one-decimal values; every mean, rate and difference
  computed here is formatted once, at the precision shown (scores at one decimal, rates at three, percentages at one).
  Intervals are Wilson 95% intervals for proportions and a seeded percentile bootstrap (2,000 resamples) for per-task
  differences.

What was seen when: this repository did not train or tune anything, and the records existed before the analysis code.
Choices made after looking at the tables are named here: the split at the 2026-10-19 harness fix, the rule that two
models are "the same" when |z| < 2 and a bootstrap interval holds 0, and the list of seven tasks left out of the core
view. Three of those seven (cr-01, ct-01, ct-04) were found by reading these same results.

## Failure analysis

### Is the order real?

<!-- report:noise -->
```text
Run-to-run noise of the no-speed score: pooled sd 1.73 points, from 14 models with
two or more runs (70 runs). Median per-model sd 0.82; largest 4.87 (nemotron-3-nano:30b-a3b-fp16).
Highest mean: qwen3.8:27b (1 run).
model                         runs  mean  vs leader      z  task-bootstrap 95% CI  same as leader
----------------------------  ----  ----  ---------  -----  ---------------------  --------------
qwen3.8:27b                      1  96.6     leader
qwen3.6:35b                      2  96.5       -0.1   -0.1           -3.4 to +1.1             yes
gpt-oss:120b                     5  95.6       -1.0   -0.5           -4.2 to +1.0             yes
nemotron-3.5-lightning:30b       2  95.4       -1.2   -0.6           -3.9 to +1.1             yes
qwen2.5:14b                      6  94.9       -1.7   -0.9           -4.0 to +0.4             yes
qwen3-coder:30b                 12  94.7       -1.9   -1.1           -4.8 to +0.4             yes
gemma4:26b                       7  93.8       -2.8   -1.5           -8.1 to -2.1              no
qwen3:32b                        6  93.7       -2.9   -1.5           -6.6 to -1.1              no
gemma4:31b-it-qat                2  93.4       -3.2   -1.5           -6.2 to -1.1              no
nemotron-3-nano:30b-a3b-fp16     5  90.7       -5.9   -3.1           -9.5 to -3.5              no
qwen2.5-coder:32b                6  90.3       -6.3   -3.4           -9.4 to -2.9              no
muse-glimmer:30b                 2  89.8       -6.8   -3.2          -12.7 to -3.9              no
gemma3:27b                       6  86.1      -10.5   -5.6          -14.6 to -6.1              no
qwq:32b                          1  81.6      -15.0   -6.1         -20.6 to -10.0              no
qwen3-vl:32b                     7  79.3      -17.3   -9.4         -23.3 to -13.1              no
llama4:scout                     2  72.8      -23.8  -11.2         -29.2 to -18.2              no
deepseek-r1:70b                  1  44.7      -51.9  -21.2         -57.8 to -45.6              no

5 of 16 other models cannot be told apart from the leader (|z| < 2 and the
interval of the per-task difference holds 0).
z = difference of means / (pooled sd x sqrt(1/n + 1/n_leader)). The interval resamples the tasks of each
model's latest run (2000 resamples, fixed seed). Both treat runs as independent draws; runs of one model were
made days apart on a shared GPU, so the sd is an estimate from few models, not a guarantee.
Dropping the 7 tasks with a known or found grader defect leaves 99 tasks;
the ranking of the 17 models has Spearman rho 1.000 between the two untrimmed rankings (the same order).
Both top-5 lines use untrimmed per-task means (every task counts; the suite's own best-and-worst trim is not
applied), so third and fourth can swap relative to the lead table.
Top 5 on all tasks:  qwen3.8:27b, qwen3.6:35b, nemotron-3.5-lightning:30b, gpt-oss:120b, qwen2.5:14b
Top 5 on core tasks: qwen3.8:27b, qwen3.6:35b, nemotron-3.5-lightning:30b, gpt-oss:120b, qwen2.5:14b
```

The two top-5 lines and the rank correlation compare untrimmed per-task means, not the suite's trimmed run aggregates
that the lead table prints, which is why third and fourth swap between the two. The leader has one run, so its mean
carries more doubt than the table's z suggests. Run-to-run spread comes from
sampling in the model, from the contended GPU, and, for the nemotron-3-nano rows, from one run that timed out far more
than its others; the pooled value is pulled up by such runs, and the median per-model value is lower. Removing the
seven defective tasks does not change the order (the rank correlation is shown above), so the grader defects below are
not what drives the ranking. A bootstrap over tasks answers a different question than the run-to-run spread: whether
another sample of 106 tasks would rank two models the same way.

### By category and over time

<!-- report:categories -->
```text
Mean quality by task category over each model's post-fix runs, whole numbers (column = task-id prefix, task counts in
the legend; in one run a 5-task category moves in steps of 20 points):
model                          an   au  bsr   ce  cr  ct   cw   eh  lc   mf   mh   ms   pe   qa   qr   rb   re   rp   rs   se   sh
----------------------------  ---  ---  ---  ---  --  --  ---  ---  --  ---  ---  ---  ---  ---  ---  ---  ---  ---  ---  ---  ---
qwen3.8:27b                   100   90  100  100  80  83  100  100  90  100   90  100  100   93  100  100  100  100   93  100  100
qwen3.6:35b                   100   98  100  100  80  78  100  100  90  100   95  100  100   97  100  100  100   80   88  100  100
gpt-oss:120b                  100   95  100  100  78  73  100   94  90  100  100  100   98  100  100   89  100   78   96   96  100
nemotron-3.5-lightning:30b    100  100  100  100  75  83  100  100  85   90  100  100   90   87   90   73  100  100   93  100  100
qwen2.5:14b                   100   89  100   98  68  78  100  100  95  100   85   97   90   91   93   86  100   95   96  100  100
qwen3-coder:30b                94   92   83  100  77  78  100  100  92  100   93   98   97   98   82   78  100   78   98  100  100
gemma4:26b                    100   89  100  100  59  68  100   99  96   97   99   94   91   93   97   74  100   90   97   90   99
qwen3:32b                     100   87  100   97  65  65  100   99  92   83   95   92   90  100   90   82  100   95   96  100  100
gemma4:31b-it-qat             100   85  100  100  80  73  100   90  90   80  100   93  100   67  100   80  100  100   83  100  100
nemotron-3-nano:30b-a3b-fp16   94   76  100   97  78  71  100   75  92   96  100   94   94   93   88   75  100   92   95   84   76
qwen2.5-coder:32b             100   89  100   60  72  62  100   90  90   80   90   88   89   71   93   88  100   87   98  100   78
muse-glimmer:30b               80   92  100  100  45  78   77  100  75   80   85  100   95   93  100   73  100  100  100   50   80
gemma3:27b                     78   95   67   88  50  75  100   85  78  100   82  100  100   89   73   34   90   97   40   93   82
qwq:32b                       100   85    0  100  50  17  100  100  60   80   70  100   73  100   50   60  100   20   80  100   80
qwen3-vl:32b                   99   59  100   79  41  64   83   86  60   80   53   79   90   99   86   15   97   76   62   63   40
llama4:scout                   75   82   67   83  50  68   87   95  65   85   95   93   63   93   80   62   90   50   97  100   85
deepseek-r1:70b                80   95   67   80  60  83   87   90  70  100    0  100  100   87    0    0  100    0    0   80   80

an analysis (5); au autonomous (10); bsr business_subscription_research (1); ce code_edit (5); cr code_read (5); ct
  catalog_tool_use (5); cw code_write (5); eh error_handling (5); lc long_context_synthesis (5); mf multi_file (5); mh
  multi_hop_retrieval (5); ms multi_step (5); pe persona (5); qa qa_quick (5); qr query_rewriting (5); rb
  retrieval_basic (5); re reasoning (5); rp retrieval_precision (5); rs retrieval_structured_output (5); se search
  (5); sh shell (5)

Run-by-run no-speed score, oldest first, for the 9 models with five or more post-fix runs (month-day of the run):
gpt-oss:120b                  10-25  95.6  10-26  95.5  10-28  94.9  10-29  96.3  10-31  95.7
qwen2.5:14b                   10-25  94.9  10-27  94.5  10-29  95.0  10-31  96.2  11-02  93.7  11-04  95.0
qwen3-coder:30b               10-25  94.1  10-26  95.3  10-27  95.1  10-28  94.3  10-29  94.2  10-30  95.0  10-31  93.8  11-01  94.2  11-02  95.2  11-03  96.4  11-04  93.5  11-05  95.1
gemma4:26b                    10-23  93.0  10-25  94.5  10-27  94.0  10-29  95.3  10-31  94.0  11-02  94.3  11-04  91.8
qwen3:32b                     10-25  94.1  10-27  93.8  10-29  92.7  10-31  95.0  11-02  93.9  11-04  92.9
nemotron-3-nano:30b-a3b-fp16  10-26  94.8  10-28  93.3  10-30  92.6  11-02  82.5  11-04  90.3
qwen2.5-coder:32b             10-25  91.1  10-27  90.3  10-29  89.1  10-31  89.3  11-02  91.4  11-04  90.9
gemma3:27b                    10-25  86.5  10-27  86.5  10-29  86.0  10-31  84.2  11-02  86.5  11-04  86.8
qwen3-vl:32b                  10-23  81.7  10-25  83.3  10-27  75.5  10-29  77.8  10-31  79.1  11-02  78.8  11-04  78.8
```

Two of the lowest columns for almost every model, code_read (cr) and catalog_tool_use (ct), are the two categories
that
hold tasks nobody solved or that never scored on tool accuracy (next section): no model scores above 80 on the first
or above 83 on the second, so those category scores partly measure the grader. Retrieval-basic (rb) is where models
differ most among the otherwise strong ones. Over time, most repeated models' runs stay inside a band of a few points;
qwen3-vl spans 7.8 points and nemotron-3-nano 12.3 (its low point is the single run of 11-02 that timed out on 24
tasks). The printed series show no steady drift, and none was tested.

### The grader

<!-- report:tasks -->
```text
Tasks that no run earned full credit on, across all 86 full runs: cr-01 (code_read, best mean quality 50.0), ct-01
  (catalog_tool_use, best mean quality 60.5)
Tasks whose tool accuracy was 0.0 in every run: bsr-01 (business_subscription_research), ct-04 (catalog_tool_use)
A keyword grader that nobody can satisfy measures the grader, not the models.

Outcomes of every task result by task difficulty (timeouts are wall-clock limits, set per difficulty):
difficulty  results    ok     timeout  error  ungrounded
----------  -------  ----  ----------  -----  ----------
easy           2838  2690  141 (5.0%)      1           6
medium         3354  3209  117 (3.5%)     20           8
hard           2924  2773   65 (2.2%)      1          85
all            9116  8672  323 (3.5%)     22          99

Task cr-03, whose scoring criterion was changed on 2026-11-02 (hour not recorded), by run date:
runs dated  runs  mean quality  full credit
----------  ----  ------------  -----------
before        61          24.6      0 of 61
on the day     8          31.2       2 of 8
after         17          55.9      9 of 17

Mean quality on the 11 tasks hit by the prompt truncation (models with full runs on both sides of the fix):
model              runs before  before  runs after  after
-----------------  -----------  ------  ----------  -----
qwen2.5-coder:32b            1    74.2           6   77.5
qwen3.8:27b                  4    75.0           1   92.4
qwen3:32b                    1    80.3           6   79.5

Post-fix runs by what outside state a task needs (no-speed score over every result of those tasks):
state needed      tasks  mean no-speed  timeout rate
----------------  -----  -------------  ------------
none                 17           96.2          2.4%
repo                 46           91.1          4.2%
scratch_files         9           87.6          2.3%
knowledge_base       27           87.0          3.8%
agent_config          6           80.0          1.6%
business_records      1           57.4          0.0%

Coupled tasks (657 post-fix results of tasks that read a file another task should have written):
  writer task earned full credit: 643 results, mean quality 89.5
  writer task did not:            14 results, mean quality 71.4
```

* **Two tasks no run solved, two tasks with tool accuracy always 0.0.** No run earned full credit on cr-01 or ct-01 in
  any of the 86 runs, and tool accuracy was 0.0 on bsr-01 and ct-04 in every run. The tables show that, not why. The
  scorer's source says bsr-01's tool accuracy was wrong because the scorer compared tool names without their
  namespace (fixed after the last run here). For the other three the cause is not established by these records; one
  recorded answer read while writing this note listed method names other than the one the criterion asks for, which is
  one answer, not a finding.
* **A criterion changed in the middle.** cr-03 named a class that no longer existed, so every model failed it; the
  criterion was changed on 2026-11-02. Full credit went from 0 of 61 earlier runs to 9 of 17 later runs. Because the
  suite recorded no grader version, anyone comparing models across that date is comparing different tests on one task.
* **A truncated prompt.** Before 2026-10-19 06:10 (local) eleven tasks were scored on a prompt that had been cut.
  Where a model has runs on both sides the shift is large for one model (qwen3.8:27b, but that side holds a single
  later run) and absent for the other two, so the effect is model-specific and its size is not known.
* **Tasks that depend on one another.** Nine tasks read a scratch file that an earlier task should have written. In
  the
  post-fix runs a failed writer is rare, so the cascade is small here, but a failure early in a run is not independent
  of the failures after it.
* **Tasks that read live state.** Most tasks read a source tree or a knowledge base that changed during the period,
  and
  two read a live ledger for the expected answer. Comparisons within a few days are fairer than comparisons across
  weeks.
* **Timeouts.** Of every task result, 3.5% hit the wall-clock limit; easy tasks, which have the shortest limit, time
  out most often. A timeout under a contended GPU is not a model failure in the usual sense, and it is counted as one.
  The vision model, qwq and muse-glimmer lose the most to it.

### Did the routing decisions hold up?

Three decisions are recorded in the platform's own configuration, two with the figures that justified them and one
without a count. The command recomputes each figure from the run tables.

<!-- report:decisions -->
```text
D1  2026-10-20  general-purpose tasks
  primary model changed from qwen3:32b to qwen3.8:27b; qwen3:32b kept as the fallback
cited figure                  recorded  recomputed  match
----------------------------  --------  ----------  -----
qwen3.8:27b|2026-10-18T23:58      96.3        96.3    yes
qwen3:32b|2026-10-18T22:44        94.0        94.0    yes

  On the 95 tasks the truncation did not affect, no-speed 97.4 against 94.3; categories where the
  new primary scored lower on mean quality: qa_quick 93.3 vs 100.0
  One run of each model, both before the harness fix.

D2  2026-10-28  code generation
  primary model changed from qwen2.5-coder:32b to qwen3-coder:30b; qwen2.5-coder:32b kept as the fallback
cited figure                        recorded  recomputed  match
----------------------------------  --------  ----------  -----
qwen3-coder:30b|2026-10-25T12:38        95.3        95.3    yes
qwen3-coder:30b|2026-10-26T13:16        96.3        96.3    yes
qwen3-coder:30b|2026-10-27T13:26        96.0        96.0    yes
qwen2.5-coder:32b|2026-10-25T15:19      92.9        92.9    yes
qwen2.5-coder:32b|2026-10-27T15:47      92.2        92.2    yes

  Tasks with full credit in every run / in some runs only / in none: new primary (3 runs) 89 / 8 / 9; old primary (2
    runs) 80 / 5 / 21.

D3  2026-11-06  vision model on the agent routes
  model retired from the agent routes after the retrieval_basic category scored 0.0 in repeated full runs
cited figure                                                 recorded  recomputed  match
----------------------------------------------------  ---------------  ----------  -----
runs of qwen3-vl:32b with the category at 0.0 (of 7)  no count stated           3    n/a
```

* **The general-purpose primary** rested on one run of each model, both before the harness fix: composite 96.3 against
  94.0. A difference of two single runs has a standard deviation of about 2.4 points at the run-to-run spread above
  (1.73 x the square root of 2), so the 2.3-point gap is roughly one standard error. The recorded note also looked at
  the
  95 tasks the truncation did not affect, where the new primary is behind in one category only, and the later data
  agree (one post-fix run of the new primary at a no-speed score of 96.6, against a mean of 93.7 over six post-fix
  runs
  of the old one). The decision looks right; the evidence it was made on was thin.
* **The code-generation primary** rests on three runs against two. Every cited composite reproduces. The tables show
  the means of the cited runs differing by 3.3 (95.9 against 92.6), the two same-day pairs by 2.4 and 3.8, and, task
  by
  task, 89 tasks with full credit in every run, 8 in some and 9 in none for the new primary against 80, 5 and 21 for
  the old. The decision note's other figures are not reproduced here.
* **The retirement of the vision model** is recorded as following zero scores on the retrieval category in repeated
  full
  runs; the decision states no count, so there is no figure to match. The tables hold three zeros in seven runs (the
  other four runs score between 13 and 43). The same model times out on about one task in four (see the timeouts
  column), which is a more likely cause of the low retrieval scores than a lack of ability; that is a reading of the
  tables, not something the records establish.

### Repository tasks

<!-- report:repo -->
```text
Held-out repository tasks (60 tasks; the repository's own tests are the grader), first attempt per task:
arm            model                     tasks  scored  solved  solve rate (95% CI)  timed out  verifier failed  unscored
-------------  ------------------------  -----  ------  ------  -------------------  ---------  ---------------  --------
base           qwen3:8b                     60      60       0      0.0% (0.0-6.0%)         39               21         0
fine-tuned v1  qwen3:8b-repotask-sft-v1     60      60       2     3.3% (0.9-11.4%)          0               58         0
fine-tuned v2  qwen3:8b-repotask-sft-v2     60      60       4     6.7% (2.6-15.9%)          0               56         0
teacher        qwen3.8:27b                  60      60      51   85.0% (73.9-91.9%)          0                9         0

Paired comparisons on the tasks both arms were scored on:
arm A                     arm B                     common tasks  only A solved  only B solved  exact McNemar p
------------------------  ------------------------  ------------  -------------  -------------  ---------------
qwen3:8b                  qwen3:8b-repotask-sft-v1            60              0              2            0.500
qwen3:8b                  qwen3:8b-repotask-sft-v2            60              0              4            0.125
qwen3:8b                  qwen3.8:27b                         60              0             51           <0.001
qwen3:8b-repotask-sft-v1  qwen3:8b-repotask-sft-v2            60              1              3            0.625
qwen3:8b-repotask-sft-v1  qwen3.8:27b                         60              0             49           <0.001
qwen3:8b-repotask-sft-v2  qwen3.8:27b                         60              0             47           <0.001

Teacher arm: all 60 tasks scored on a first attempt (runs that errored at sandbox setup are not attempts and are not
  counted). Newest run 2026-12-18T22:09:44Z.
A run that exceeded its wall-clock budget counts as not solved; a task whose runs all errored before it started is
  'unscored', not a failure, and is left out of the rate.
The base arm timed out on 39 of its 60 misses, so its rate says little about what it could do with a longer budget.

Longest held-out run of each arm, any attempt (seconds); a wall-clock limit is recorded only on a run that hit it:
arm            model                     runs  longest run  limit recorded
-------------  ------------------------  ----  -----------  --------------
base           qwen3:8b                    63          940           600 s
fine-tuned v1  qwen3:8b-repotask-sft-v1    60          221   none recorded
fine-tuned v2  qwen3:8b-repotask-sft-v2    60          328   none recorded
teacher        qwen3.8:27b                 60          248   none recorded
Runs that hit a limit lasted 612 to 700 s, past the limit, and the longest run that did not time out lasted 940 s (the
  base arm; error class 'verifier_failed'); the records do not say what the extra time is.

Teacher, first attempt on the pool of tasks outside the held-out list, by task class (the training task lists
were drawn from this pool, so these passes are not an evaluation):
task class       tasks  solved  solve rate (95% CI)
---------------  -----  ------  -------------------
docstring_docs      14      12   85.7% (60.1-96.0%)
lint_type_fix        7       5   71.4% (35.9-91.8%)
multi_file_fix     164     127   77.4% (70.5-83.2%)
single_file_fix    214     167   78.0% (72.0-83.1%)

Teacher pool by where the task came from ('unrecorded' = runs made before the field existed):
source       tasks  solved  solve rate (95% CI)
-----------  -----  ------  -------------------
authored        39      31   79.5% (64.5-89.2%)
auto_commit    346     275   79.5% (74.9-83.4%)
unrecorded      14       5   35.7% (16.3-61.2%)

A pass counts as a solve only if the harness did not mark it vacuous (the tests passed but no source file changed,
so they were already green before the patch). The harness marked 6 runs vacuous; 3 of them are first
attempts that would otherwise have counted as solves.
```

* **The three 8B arms are not separated.** The tuned arms solve 2 and 4 of 60 against 0 for the base arm; no pairwise
  difference is significant, and the intervals overlap widely. The base arm timed out on 39 of its 60 tasks (its
  timeouts record a limit of 600 seconds). No teacher or fine-tuned held-out run lasted longer than 330 seconds (the
  longest is 328), so the time limit affects only the base arm's 0%, not the comparison of the other arms. The limits
  of the teacher and the fine-tuned arms are not recorded in the tables, because only a run that hit its limit records
  one. The three arms were run on different days (base 2026-11-07 and 11-08, v1 11-08, v2 11-12).
* **What the fine-tuned arms are.** The base arm is the model tag `qwen3:8b`. v1 and v2 are Qwen3-8B weights
  (whether they equal the weights behind that tag is not recorded) fine-tuned for 3 epochs at a learning rate of 1e-4
  on examples built from the teacher's recorded runs on pool tasks:
  78 examples from 43 tasks for v1 (built and trained on 2026-11-07), 305 examples from 166 tasks for v2 (built
  2026-11-11). Whether the adapter was low-rank, and which of the teacher's runs were kept, is not recorded here.
  These
  figures come from the original training records; this repository cannot check them.
* **The held-out list was fixed before anything was built or run on it.** The 60 tasks were listed on 2026-11-07 at
  06:29
  UTC. The first fine-tuning set was built at 20:05 UTC the same day, the first held-out run (the base arm) is dated
  21:02 UTC that day, and the second fine-tuning set was built on 2026-11-11 (22:12 UTC). Those times come from the
  list's own written-at stamp, the training sets' manifests and the run log, not from anything in this repository. The
  extraction checked that no held-out task is in the pool or in any of the three training-task lists (overlap 0;
  `repo_task_checks` in `data/MANIFEST.json`); this repository cannot re-run that check, but `verify` checks that no
  task id is in both the held-out split and the pool. A separate read of the two training sets found no example from a
  held-out task.
* **The teacher's tasks were re-pointed after the repository's history was rewritten.** The history was rewritten
  between the 8B
  runs (2026-11-07 to 11-12) and the teacher's scored re-run (2026-12-18), which is why the teacher's first-pass runs
  errored at sandbox setup: the 60 tasks pointed at commits that no longer exist. In the re-run each task points at
  the
  rewritten commit that an old-to-new commit map gives. The old commits no longer exist, so the full repository the 8B
  arms saw cannot be compared with the one the teacher saw. What could be compared, from the original records: all 60
  old
  commits and their parents map to rewritten commits that exist; the parent relation is kept for all 60; the files
  each
  task touches are all changed in the rewritten commit, and the changed-line total equals the one recorded when the
  task
  was mined, for all 60; and 59 of the 60 base-arm first-attempt patches (the sixtieth run left no patch) apply
  cleanly to
  the rewritten parent's version of the files they touch. No task differed on any of these checks. They do not show
  that every other file of the repository is unchanged, so identical content is not shown for the whole tree, and the
  teacher row is reported for all 60 tasks, not with and without any subset. This repository cannot repeat these
  checks.
* **The teacher arm.** In the first pass every teacher run on the held-out tasks errored at sandbox setup (two
  attempts
  on each of the 60 tasks); those are errors of the harness, not failures of the model, and are kept out of every
  rate. A re-run then gave every task a scored first attempt; its log (a record outside this repository) states
  10-minute
  attempts, the same 600 seconds as the base arm's timeouts, and no teacher run lasted longer than 248 seconds. The
  teacher is a larger model than the 8B arms, so the gap between the teacher and the two fine-tuned arms is model size
  (and whatever training did), not time: the paired table says how much further a bigger model gets on these tasks,
  not what fine-tuning gained. A same-budget paired re-run of the
  8B arms was running when the tables were cut and is not in this release: `data/MANIFEST.json` records the cutoff
  (`extracted_through`), and later runs would be later attempts, which the first-attempt rule here does not use.
* **Selection effect.** Most tasks were mined from commits that the platform's own agent pipeline made, so they are
  tasks the pipeline's own tests already accepted, and they may be easier or cleaner than work a person would bring.
  The pool table splits by source; the intervals overlap, and 'authored' rests on few tasks.
* **A pass is a pass of the repository's tests**, which can be weak; a vacuous pass is the one weakness the harness
  detects, and it is not counted.

### Needle recall

<!-- report:niah -->
```text
Long-context needle recall, one run per row (10 depths x 3 trials = 30 single-needle probes; 3 multi-needle
probes of 10 needles each, so the multi recall moves in large steps):
model                       kv cache      context  think   single found  single recall (95% CI)  missed: wrong  missed: no answer  multi recall  prompts cut
--------------------------  ------------  -------  ------  ------------  ----------------------  -------------  -----------------  ------------  -----------
gpt-oss:120b                f16           32768    medium         29/30      96.7% (83.3-99.4%)              1                  0         0.333            0
gpt-oss:120b                f16           65536    medium         24/30      80.0% (62.7-90.5%)              6                  0         0.000            0
gpt-oss:120b                f16           131072   medium         19/30      63.3% (45.5-78.1%)              9                  2         0.133            0
gpt-oss:120b                q8_0          32768    medium         29/30      96.7% (83.3-99.4%)              1                  0         0.967            0
gpt-oss:120b                q8_0          65536    medium         22/30      73.3% (55.6-85.8%)              7                  1         0.233            0
gpt-oss:120b                q8_0          98304    medium         23/30      76.7% (59.1-88.2%)              6                  1         0.600            0
gpt-oss:120b                q8_0          131072   medium         17/30      56.7% (39.2-72.6%)             11                  2         0.367            0
nemotron-3.5-lightning:30b  q8_0          32768    medium         30/30    100.0% (88.6-100.0%)              0                  0         0.900            0
nemotron-3.5-lightning:30b  q8_0          65536    medium         29/30      96.7% (83.3-99.4%)              0                  1         0.933           11
nemotron-3.5-lightning:30b  q8_0          131072   medium         29/30      96.7% (83.3-99.4%)              1                  0         0.833            0
qwen3.6:35b                 q8_0          32768    medium         30/30    100.0% (88.6-100.0%)              0                  0         0.967            0
qwen3.6:35b                 q8_0          65536    medium         30/30    100.0% (88.6-100.0%)              0                  0         1.000            0
qwen3.6:35b                 q8_0          131072   medium         30/30    100.0% (88.6-100.0%)              0                  0         0.967            0
qwen3.8:27b                 q8_0          32768    medium         30/30    100.0% (88.6-100.0%)              0                  0         1.000            0
qwen3.8:27b                 q8_0          65536    medium         30/30    100.0% (88.6-100.0%)              0                  0         1.000            0
qwen3.8:27b                 q8_0          131072   medium         30/30    100.0% (88.6-100.0%)              0                  0         1.000            0
qwen3.8:27b                 q8_0_nothink  32768    off            30/30    100.0% (88.6-100.0%)              0                  0         1.000            0
qwen3.8:27b                 q8_0_nothink  131072   off            30/30    100.0% (88.6-100.0%)              0                  0         1.000            0
missed: wrong = a single-needle probe answered with another needle's code; missed: no answer = the probe used its
whole output-token budget without answering; prompts cut = prompts the server reported as truncated.

Key-value cache type, same model and context length (single-needle probes found, exact Fisher test):
model         context  f16 found  q8_0 found      p
------------  -------  ---------  ----------  -----
gpt-oss:120b    32768      29/30       29/30  1.000
gpt-oss:120b    65536      24/30       22/30  0.761
gpt-oss:120b   131072      19/30       17/30  0.792

Single-needle probes found, by depth in the filler (0.05 = near the start), runs below full recall:
model | cache | context                 0.05  0.15  0.25  0.35  0.45  0.55  0.65  0.75  0.85  0.95
--------------------------------------  ----  ----  ----  ----  ----  ----  ----  ----  ----  ----
gpt-oss:120b|f16|32768                   3/3   3/3   2/3   3/3   3/3   3/3   3/3   3/3   3/3   3/3
gpt-oss:120b|f16|65536                   3/3   2/3   3/3   2/3   2/3   1/3   2/3   3/3   3/3   3/3
gpt-oss:120b|f16|131072                  2/3   2/3   2/3   1/3   2/3   2/3   1/3   1/3   3/3   3/3
gpt-oss:120b|q8_0|32768                  3/3   3/3   2/3   3/3   3/3   3/3   3/3   3/3   3/3   3/3
gpt-oss:120b|q8_0|65536                  3/3   3/3   3/3   1/3   2/3   1/3   1/3   2/3   3/3   3/3
gpt-oss:120b|q8_0|98304                  3/3   2/3   1/3   3/3   3/3   2/3   1/3   3/3   3/3   2/3
gpt-oss:120b|q8_0|131072                 3/3   1/3   2/3   1/3   1/3   3/3   0/3   2/3   1/3   3/3
nemotron-3.5-lightning:30b|q8_0|65536    3/3   3/3   3/3   3/3   3/3   3/3   3/3   3/3   3/3   2/3
nemotron-3.5-lightning:30b|q8_0|131072   3/3   3/3   3/3   2/3   3/3   3/3   3/3   3/3   3/3   3/3
```

* **One model degrades with length and the others do not.** The 120B model finds 29 of 30 single needles at 32,768
  tokens and 17 to 19 of 30 at 131,072. Its misses are mostly a wrong code (another needle's), not a missing answer.
  Whether that is distraction by the other planted codes or something else is not known from these records.
* **The harness's own wrong-answer count is larger than the wrong rows in the probe table.** In 17 of the 18 runs it
  equals the single-needle probes answered with another needle's code plus the multi-needle probes that were wrong or
  only partly right; the other run (nemotron-3.5-lightning at 65,536 tokens, 2 against 1) differs by one and the
  reason is not recorded.
* **Key-value cache type made no detectable difference** at any length (the smallest p is 0.76); with 30 probes per
  cell, a real difference of a few probes would not show.
* **Three multi-needle probes per run** give that recall a coarse step shape; it is shown, not interpreted.
* **The needles are synthetic codes in documentation filler**; real long-context work is not like that.

### Weekly answer recall

<!-- report:rag -->
```text
Answer recall of a fixed question set (24 questions) on a fingerprinted corpus, weekly. 'epoch' counts changes of the
corpus fingerprint; rows of different epochs are different tests. The 'extractive' row is a no-model baseline.
run (UTC)         epoch  generator         answer recall  retrieval ceiling  vital recall  gold-source citations  latency ms
----------------  -----  ----------------  -------------  -----------------  ------------  ---------------------  ----------
2026-09-24 11:56  1      extractive                0.709              0.709         0.736                  0.513       11091
2026-09-24 12:01  1      ollama:qwen3:32b          0.240              0.771         0.292                  0.901        8573
2026-09-26 10:29  2      ollama:qwen3:32b          0.728              0.966         0.830                  0.880       32830
2026-10-06 02:36  2      ollama:qwen3:32b          0.763              0.960         0.882                  0.779        9034
2026-10-13 02:35  2      ollama:qwen3:32b          0.766              0.971         0.896                  0.726        7459
2026-10-20 02:35  2      ollama:qwen3:32b          0.766              0.960         0.896                  0.764        7977
2026-10-27 02:30  2      ollama:qwen3:32b          0.746              0.971         0.868                  0.730        5772
2026-11-03 03:31  2      ollama:qwen3:32b          0.759              0.963         0.875                  0.773        5710
2026-11-10 03:38  3      ollama:qwen3:32b          0.699              0.909         0.812                  0.800        5470
2026-11-17 03:38  3      ollama:qwen3:32b          0.750              0.927         0.875                  0.761        8962
2026-11-24 03:30  3      ollama:qwen3:32b          0.737              0.919         0.847                  0.745       21229
2026-12-08 03:32  3      ollama:qwen3:32b          0.770              0.913         0.889                  0.831        5235

By epoch, model-generated rows:
epoch       first        last  rows  mean answer recall     sd  mean ceiling
-----  ----------  ----------  ----  ------------------  -----  ------------
1      2026-09-24  2026-09-24     1               0.240    n/a         0.771
2      2026-09-26  2026-11-03     6               0.755  0.015         0.965
3      2026-11-10  2026-12-08     4               0.739  0.030         0.917

Lowest value: 2026-09-24 12:01 UTC at 0.240; the other model-generated rows have median 0.754 (MAD 0.012, robust z
-28.4). It is the only model-generated row of its corpus epoch, so no row under the same fingerprint can be compared
with it. The same generator scored 0.728 on 2026-09-26, under the next corpus fingerprint (retrieval ceiling 0.966
against 0.771). The records do not say why the value is low. The retrieved text held 0.771 of the weighted facts and
the answer 0.240, which points at the answer side or at the corpus definition and does not decide between them.
```

The series is flat within a corpus epoch (sd 0.015 over six rows) and shifts a little when the corpus changes; the
retrieval ceiling moves more than the answer recall does, and the answers hold about 0.2 less of the weighted facts
than the retrieved text did. The first model-generated row is the outlier the report labels: 0.240. It is the only
model-generated row of its epoch, so it cannot be compared with a neighbour under the same fingerprint, and the next
row, two days later under a new fingerprint, is 0.728. The records do not say why; the corpus definition changing is
as
likely as a bad run, and it is left in every table rather than removed.

## What this does not do

* **It cannot re-run anything.** The records come from files that also hold prompts, model outputs, file paths and
  business material; those are not published, and the extraction script that produced `data/` stays with them. What is
  here is a derived copy with a hash per file. A reader can check that the tables are consistent with each other and
  with
  the recorded aggregates; a reader cannot check them against the originals.
* **It is not a leaderboard.** One harness whose answer post-processing changed during the period (see "How to read
  it"), one platform's tasks, local models served by one server, a shared GPU, and model tags whose weights were not
  recorded.
* **It publishes 8 of the 106 task texts.** The others name internal components or paths; the tables carry ids,
  categories, difficulty, criteria counts and a note on what outside state a task needs.
* **It does not measure speed.** Elapsed seconds and the speed score are in the tables as recorded, with the
  contention caveat; no figure in this README ranks speed.
* **It does not use the platform's production telemetry.** A tool-hallucination counter that recorded 0 in every row
  and a text-heuristic quality score are not used here; every score comes from a code grader or a test run.
* **It makes no causal claim** about why a model did better or worse, and it does not say any model is good enough
  for any job.

Known issues are listed in [`KNOWN_ISSUES.md`](https://github.com/Plerity/local-model-eval-history/blob/main/KNOWN_ISSUES.md).

## How this was written

This code was written with AI coding assistants (Claude Code) on the author's own agent platform, under a person's
direction. The agents ran the evaluation with the commands in this README, and the figures above are copied from the
files those commands wrote. Before release, separate AI review passes read the files (every authored file in full;
generated data by script and by sample), and a person approved the release.

In this repository the evaluations themselves are records of runs made earlier by the platform's agents; the commands
in
this README print the tables from those records.

## Issues and pull requests

Bug reports are welcome, with a made-up table that shows the problem and never real data (see
[`SECURITY.md`](https://github.com/Plerity/local-model-eval-history/blob/main/SECURITY.md)). This is maintained by one
person; there is no promise of support or of a reply time.

## License

Apache License 2.0; see [`LICENSE`](https://github.com/Plerity/local-model-eval-history/blob/main/LICENSE) and
[`NOTICE`](https://github.com/Plerity/local-model-eval-history/blob/main/NOTICE). "Plerity" is a name of Plerity, Inc.;
the license does not grant use of it, and no trademark license is granted.
