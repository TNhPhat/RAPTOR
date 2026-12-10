# Benchmark artifact bundle

[Download the benchmark data and logs ZIP from Google Drive](https://drive.google.com/file/d/1oLz3RiMNYzR-9U3xxGWOIMwxZe5EV5l6/view?usp=sharing).

- Drive filename: `raptor-benchmark-data-logs.zip`
- Size: 889,849,215 bytes (about 849 MiB)
- SHA-256 of the prepared archive: `09957de2d813fb5cb86c51e3147b8d96d94c216a52b40fb79ef4382cd65fcc34`

Extract the ZIP at the repository root. The archive uses these paths:

- `data/`: frozen manifests and prepared JSONL inputs for QuALITY and LongBench.
- `data/upstream/`: QASPER v0.3 archives, including the evaluator, and the pinned NarrativeQA metadata and full-story snapshot.
- `results/final/logs/`: saved per-question answers, metrics, tree statistics, and tree archives for the five benchmark datasets.
- `results/audit/`: saved audit records.

The repository provides the benchmark source and pins configuration snapshots and exact evaluated question IDs. See [the run registry](../results/run_registry.json) for per-file hashes and [reproducibility status](reproducibility.md) for validation coverage. The ZIP includes the full NarrativeQA story snapshot. Review dataset terms before redistributing it.

To verify the ZIP after downloading, run `Get-FileHash -Algorithm SHA256 raptor-benchmark-data-logs.zip` in PowerShell or `sha256sum raptor-benchmark-data-logs.zip` on Linux.
