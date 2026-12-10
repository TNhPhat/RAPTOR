# Reproducibility and validation status

Updated 2026-12-10 from the current saved benchmark logs. Cleanup used the final consolidated log set specified by the project owner. No official benchmark scorer, GPU inference, tree build, Kaggle submission, or paid API call was run as part of this cleanup.

## Evidence used

- Final answer, metric, tree-stat and tree archives from the consolidated handoff logs.
- Frozen source manifests and the resolved YAML embedded in each final tree archive.
- The saved `benchmark_metrics.csv` values copied into `results/summary.csv`; no scores were recalculated.
- Exact evaluated IDs checked against the frozen report manifests and written to `data/evaluated_cohorts.json`.

The repository's default config hash `732ea7420795c578df4b241daba11e5f4798b28742012011a55af6f84e7b19a6` applies to QuALITY and LongBench. QASPER uses `d8253440e25a9c48f5f0fc8c6620615081bd62f402594791c4cbcec412a1f62a`; NarrativeQA uses `a3b77ce039650aee15a6f26996f2cdcf76d6e726fe6148036d2dfe366f35ab96`. The exact QASPER and NarrativeQA YAML snapshots are stored in `config/resolved/`. These records do not support describing every dataset as one identical run configuration.

## NarrativeQA result selection

An earlier diagnostic record dated 2026-12-07 reported D METEOR 14.22 from an earlier D-skip answer file. The final consolidated answer log records the later reader-facing resummary rows, and its saved metric file records D METEOR 17.356 (shown as 17.36 in the report). The final answer file SHA-256 is `82d2e83c1ffe8698504bc68ae20607c69ef792da6b0b31eada5f0b3c75f10a78`; the saved metric CSV SHA-256 is `45fa1e64d630f4c2414e79ffd238b82a50ce680c8e6604a49a0ce18012ba1f44`. Both use config hash `a3b77ce039650aee15a6f26996f2cdcf76d6e726fe6148036d2dfe366f35ab96`, but the D answer sets differ. Per the project's instruction, the latest consolidated log is the result source; cleanup did not recalculate either score.

The frozen NarrativeQA manifest retains the full 355-story report candidate set. The evaluated cohort file records the observed 130 stories and 3,863 questions actually present in the final paired C/D logs. The generic frozen-manifest policy text still describes a full report split; the evaluated-cohort file is the exact run scope. Do not describe this score as a full-test result or a prespecified random subset.

## Levels of reproducibility

| Level | Status | What is available |
|---|---|---|
| L1: score saved answers | Source available; official scoring not run during cleanup | Scorers, saved predictions in the handoff ZIP, frozen IDs, exact NarrativeQA evaluated cohort and evaluator provenance |
| L2: replay the reader | Not run | Reader scripts are in the repository, and saved trees are in the Drive ZIP |
| L3: full reproduction | Not run | Build and launch source/config are present; raw source payloads, live summarization API calls and end-to-end rebuild were not used in cleanup |

## Checks

- Config and frozen-manifest SHA-256 values read and compared with saved log metadata.
- Answer condition counts, unique question IDs, article mappings and subset coverage checked against frozen manifests. These are integrity checks, not score calculations.
- Saved metrics copied from the final `benchmark_metrics.csv` files. No metric was recomputed.
- Full baseline `pytest -q` was started with the repository's Numba-disabled test setup but stopped after the UMAP/GMM test continued consuming CPU for several minutes. It is not marked as passed. The follow-up run passed 38 tests with the UMAP/GMM test deselected. Lint, formatting, compilation, lockfile validation, and the synthetic demo also passed.
- The local artifact ZIP passed its CRC check. An anonymous Drive request returned ZIP bytes and the expected file size. Data redistribution rights remain unverified.

## Optional commands

Use a new output path when scoring. To score the observed NarrativeQA subset, pass `--evaluated-cohort data/evaluated_cohorts.json`; omitting that option preserves the scorer's full-manifest behavior. Do not point commands at official predictions unless the reviewer explicitly chooses to run the optional scoring step.
