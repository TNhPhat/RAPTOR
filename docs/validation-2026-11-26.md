# Validation record - 2026-11-26

Scope: Lab 03 section 3.3 item 4, adapted RAPTOR benchmark.
Environment: Windows, Python 3.12.12, uv lockfile in repository. Caches, temporary
files, downloaded checkpoint and virtual environment are on D: and ignored by Git.

## Passed

- `uv sync --locked`: base environment installs without the optional model extra.
- `uv sync --locked --extra models`: CPU model dependencies install.
- `uv run python -m pytest -q`: **20 passed** after the final functional changes.
  Tests cover gateway route/Authorization using a synthetic credential, bounded
  retry and persistent disabled budgets, no gold in prompts, manifest exclusion,
  source offsets, MuSiQue title retention, strict metrics, actual UMAP/GMM with JIT
  disabled, parent provenance, whole-run mocked inference/resume and fingerprint
  guards, and snapshot revision pinning without private Transformers metadata.
- `uv run ruff check .` and `uv run ruff format --check .` pass.
- `uv lock --check` passes.
- `uv run raptor-bench demo --out runs/synthetic-demo`: 18 fixture leaves and 7
  fixture summaries; all three retrieval methods execute. This is software evidence,
  not a research-quality score.
- Real cl100k tokenizer loads; `A library contains books.` counts as 5 tokens.
- `uv build` succeeds. Wheel inspected: CLI and current snapshot-resolution code
  included; both project/upstream licenses included; no env, dataset, run or cache
  directories in the wheel.

## Not validated / blocked by local resources

- No real gateway/DeepSeek inference was requested; no paid benchmark was run.
  Model availability, account entitlement, supported decoding fields and actual
  gateway response shape still need authenticated preflight with the user's key.
- The public SBERT checkpoint was downloaded. Its real CPU loading attempt hit
  Windows error **1455: paging file too small**. Retrying with one BLAS/OMP/MKL
  thread still hit the same error. We did not change system pagefile/security
  settings or substitute another embedding model. Real embedding inference and
  end-to-end research evaluation remain unverified on this machine.
- Early UMAP native-JIT import also hit memory pressure. Tests run its actual
  mathematics with JIT disabled; this does not establish native-JIT performance.
- Real QuALITY/MuSiQue benchmark data were not scored. Loader tests use synthetic
  official-format fixtures; data release/version and sample counts need checking
  when the public files are downloaded.

The implementation is committed as prepared benchmark code, not as a claim that
any paper result, human review, statistical advantage or full reproduction exists.
