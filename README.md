# RAPTOR Lab 3 benchmark

This repository contains the code and saved evidence for an adapted RAPTOR reproduction and the additional LongBench evaluation. It covers benchmark experiments only; the HCMUS student-handbook application is outside this repository's scope.

RAPTOR is adapted from the [upstream implementation](third_party/raptor/README.md) and its paper. Our tree summarizer is GLM-5.3-Flash rather than the paper's `gpt-3.5-turbo`. The reader is the pinned UnifiedQA v2 T5-3B checkpoint in FP32. The saved run configs are indexed in [`config/benchmark_index.json`](config/benchmark_index.json); they differ across datasets, so do not assume one YAML describes every run.

## Saved benchmark results

The values below are copied from the final saved `benchmark_metrics.csv` files. Cleanup did not rescore official predictions. `B` is BM25 over leaves, `C` is SBERT leaf-only retrieval, and `D` is RAPTOR tree retrieval.

| Dataset | Metric | B: BM25 | C: SBERT leaf-only | D: RAPTOR | Questions |
|---|---|---:|---:|---:|---:|
| QuALITY development subset | Accuracy (%) | — | 57.86 | 58.85 ± 2.93 | 337 per seed; 3 seeds |
| QASPER test | Answer F1 | — | 35.99 | 36.49 | 1,451 |
| NarrativeQA test subset | METEOR | — | 14.96 | 17.36 | 3,863 of 10,557 |
| HotpotQA LongBench v1 | Token F1 | 44.68 | 39.12 | 39.78 | 200 |
| 2WikiMQA LongBench v1 | Token F1 | 37.55 | 43.27 | 40.29 | 200 |

For QuALITY, HARD accuracy is 52.38% for C and 53.97% ± 2.58 for D over 147 questions. The QuALITY report cohort contains 18 development articles and uses tree seeds 42, 43, and 44. QASPER uses all 416 test papers. NarrativeQA includes 130 of 355 test stories; tree summarization API cost limited the run. This was the observed completed subset, not a prespecified random sample.

Final D answers include the recorded oversized-node handling and reader-facing summary replacements. The saved D logs contain the effective policy per row; the policy is not identical across every dataset. These results describe the finalized saved outputs, not an untouched single-pass RAPTOR run. See the [run registry](results/run_registry.json) and [reproducibility notes](docs/reproducibility.md).

## Repository contents

- `src/raptor_bench/`: reusable data, indexing, retrieval, provider and scoring modules.
- `scripts/`: frozen-data preparation, tree building, Kaggle readers, collection and scoring entry points.
- `config/`: the pinned default config and a dataset-to-run index. Resolved QASPER and NarrativeQA config snapshots are preserved under `config/resolved/`.
- `data/`: frozen manifests and exact evaluated question/article IDs. Raw dataset payloads are not committed.
- `results/`: compact saved metrics, tree statistics and run provenance. Full per-question logs and tree archives are kept outside Git; Drive upload status is in [`docs/artifacts.md`](docs/artifacts.md).
- `third_party/raptor/`: upstream RAPTOR source pinned as a Git submodule and used with attribution.

The repository contains one Jupyter notebook, the upstream `third_party/raptor/demo.ipynb`. The benchmark runs were launched through Python scripts; that demo is not the benchmark runner.

## Setup and offline checks

Use Python 3.12 and [uv](https://docs.astral.sh/uv/). From the repository root:

```powershell
git submodule update --init --recursive
uv sync --locked
uv run python -m pytest -q
uv run raptor-bench demo --out runs/synthetic-demo
```

The demo uses synthetic inputs and makes no network or model calls. It checks software behavior; it is not a benchmark result. The tests exercise the actual UMAP/GMM implementation and can take longer when Numba JIT is disabled.

To use the optional GLM summarizer, install the model extra and configure `FEATHERLESS_KEY` locally. Kaggle submission scripts require an explicit `RAPTOR_KAGGLE_OWNER` or `--owner`; no account name or credential is stored in the repository. Never commit `.env` or Kaggle credentials.

## Scoring and artifacts

The optional scorers are `scripts/score_paper.py` and `scripts/score_bm25.py`. They can be inspected with `--help`. NarrativeQA's observed subset is described by [`data/evaluated_cohorts.json`](data/evaluated_cohorts.json); pass it with `--evaluated-cohort` when scoring that subset. Scorer output must go to a new path so saved results are not overwritten. Official predictions were not rescored during this cleanup.

The consolidated answer logs, per-dataset metrics, tree statistics, configs, manifests and tree archives are excluded from Git. Download the [benchmark data and logs ZIP](https://drive.google.com/file/d/1oLz3RiMNYzR-9U3xxGWOIMwxZe5EV5l6/view?usp=sharing) from Google Drive. See [artifact contents and extraction steps](docs/artifacts.md). The repository keeps compact results and per-file hashes in [`results/run_registry.json`](results/run_registry.json). No official predictions were rescored during cleanup.

## Protocol and status

- [Benchmark protocol and cohorts](docs/benchmark_protocol.md)
- [Artifacts and access status](docs/artifacts.md)
- [Reproducibility and validation](docs/reproducibility.md)
- [Method and attribution](docs/method.md)
- [Original run protocol](docs/paper-benchmarks-protocol.md)

The stored results are an adapted reproduction. Hosted summarizer outputs may vary, NarrativeQA is a subset, and the final D logs contain recorded post-run repairs. No claim of bitwise-identical reproduction is made.
