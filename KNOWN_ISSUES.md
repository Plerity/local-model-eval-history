# Known issues in 0.1.0

Defects in the recorded data and the harness that produced it, and limits of this repository. Each is also stated where
the affected figure is printed. None is fixed, because the records are not edited to move a figure.

## The suite and its grader

1. **Speed is wall-clock time on a shared GPU.** The suite's speed score and the speed term of its composite depend on what
   else the GPU was doing. No figure here ranks speed; the lead table ranks on the no-speed score.
2. **Timeouts count as failures.** A task that reaches its wall-clock limit is "not completed" with the quality it had.
   For slow models this is a large share of the lost points.
3. **Seven runs record answer post-processing (`response_guards` = `benchmark`); the other 79 do not record it.** The 7 runs
   are of 4 models (qwen3.8:27b, qwen3.6:35b, gemma4:31b-it-qat, muse-glimmer:30b), all from 2026-11-06 on. The post-processing
   can add reference text to an answer, which the keyword grader then matches (per the harness's configuration; this repository
   cannot check it). Whether the 79 other runs had it is unknown and
   its effect on scores was not measured. The two top rows of the lead table are exactly runs with it on, so their lead over
   the rest is not established.
4. **Two tasks (cr-01, ct-01) never earned full credit in 86 runs, and two (bsr-01, ct-04) never scored tool accuracy
   above 0.0.** The cause of bsr-01 is known (the scorer compared tool names without their namespace); the others are
   not established.
5. **The scoring criterion of cr-03 was changed on 2026-11-02**, and the suite recorded no grader version, so scores of
   that task before and after are not comparable. The hour of the change is not recorded.
6. **Eleven prompt-dependent tasks were scored on a truncated prompt in every run before 2026-10-19 06:10 (local).** Runs
   before that time are listed apart and not ranked.
7. **Some tasks read live state.** Most tasks read a source tree or a knowledge base that changed during the eight weeks;
   two read a live results ledger for the expected answer. Nine tasks read a scratch file that an earlier task of the
   same run should have written.
8. **The suite's own catalog header says 101 tasks; the catalog defines 106** (plus eight opt-in tasks that are not part of
   a full run). Every full run in this repository holds 106 task results.
9. **Aggregates drop the best and worst task by composite**, as the suite does. The tables show the recorded aggregates,
   and `verify` reproduces them from the task rows.
10. **Model tags are not model identities.** The weights, quantisation and server version behind a tag were not recorded,
   so a tag's behaviour could have changed between runs.
11. **Different numbers of runs per model** (1 to 12) and different dates: models were not run in one sitting.

## Repository tasks

12. **Selection effect.** Most tasks were mined from commits made by the platform's own agent pipeline.
13. **The teacher arm was scored after an earlier, fully errored pass.** Every first-pass run errored at sandbox setup;
   those runs are reported as errors, not failures, and a re-run gave all 60 tasks a scored first attempt. The teacher
   is a larger model than the 8B arms, so the paired comparison says what size buys on these tasks, not what training
   gained.
14. **The teacher's tasks were re-pointed after the repository's history was rewritten**, and the repository content the 8B
   arms saw cannot be compared with it as a whole tree (the old commits no longer exist). What could be compared (parents,
   changed files, changed-line totals, base-arm patches) matched for all 60 tasks; whole-tree identity is not shown.
15. **The held-out list's date, the training-set sizes and the teacher re-run's 10-minute limit come from original records
   that are not in this repository** (the list's written-at stamp, the training sets' manifests, the run log). This
   repository cannot check them.
16. **The three 8B arms were run on different days.** The base arm's 0% is partly a time effect (39 of 60 timed out at a recorded
   600-second limit; the other 21 failed the repository's tests); no teacher or fine-tuned held-out run lasted over 330 seconds. Those arms' own limits are not
   recorded in the tables.
17. **A same-budget paired re-run of the 8B arms was running after the cutoff and is not in this release.** The tables
   stop at `extracted_through` in `data/MANIFEST.json`; later rows would be later attempts, which the first-attempt
   rule does not use.

## Other families

18. **Needle recall** uses synthetic codes in documentation filler, 30 single-needle probes and 3 multi-needle probes per
   run. The harness's own wrong-answer count equals the probe table's wrong rows (single probes plus wrong or partly right
   multi probes) in 17 of 18 runs; the other differs by one, for a reason not recorded.
19. **The first weekly answer-recall row of the model-generated series (0.240) is unexplained**; it is the only
   model-generated row of its corpus epoch.
20. **The routing decision on the vision model states no count** of the runs that scored zero on the retrieval category;
   the tables hold three zeros in seven runs.

## This repository

21. **The extraction script is not published**, so the tables cannot be re-derived from the original files. The hashes in
   `data/MANIFEST.json` and the cross-table checks show the tables have not changed since extraction, not that the
   extraction was right. The repository-task table is checked for internal consistency (status against error class, passes,
   cutoff, 60 held-out tasks), not against the originals.
22. **Eight of the 106 task texts are published**; the rest are withheld.
23. **The platform's production telemetry is not used.**
24. **Tested on Python 3.11, 3.12, 3.13 and 3.14** (the latest patch of each) on Linux. Windows and macOS have not been
   tried.
