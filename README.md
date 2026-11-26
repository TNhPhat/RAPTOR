# RAPTOR - Lab 03, section 3.3 item 4

A controlled **adapted reproduction and additional evaluation**, using the user's
direct Featherless API through the OpenAI SDK. The reader and summarizer both use
`zai-org/GLM-5.3-Flash`.
No OpenAI service key is required.

The benchmark compares **BM25**, **SBERT leaf-only**, and **RAPTOR collapsed-tree**
with the same reader, source text and context budget, on:

- **QuALITY**: a labeled held-out development subset of an original RAPTOR dataset;
- **MuSiQue-Ans**: an additional dataset not evaluated in the RAPTOR paper.

This repository has **no measured research results yet**. The no-network demo and
mock API tests verify software only. Different models/subsets mean scores must
not be claimed as exact reproductions of the paper's GPT/UnifiedQA results.

## 1. Install

Python 3.12 and [uv](https://docs.astral.sh/uv/) are required. From the repository:

```powershell
git submodule update --init --recursive
# Optional: keep downloads on the drive containing this repo.
$env:UV_CACHE_DIR = "$PWD/.uv-cache"
$env:UV_PYTHON_INSTALL_DIR = "$PWD/.python"
$env:TEMP = "$PWD/.tmp"
$env:TMP = $env:TEMP
New-Item -ItemType Directory -Force $env:TEMP | Out-Null
uv sync --locked
uv run python -m pytest -q
uv run raptor-bench demo --out runs/synthetic-demo
```

The CLI defaults OpenBLAS/OMP/MKL thread counts to one before loading numeric
libraries (overridable by environment); this avoids excessive worker memory.
The demo does not download an embedding model, load API keys, or make network
calls. It uses explicitly synthetic TF-IDF vectors, a fixture tokenizer and a
fixed answer; its output is **not a model-quality benchmark**.

For real evaluation, install the model extra (CPU PyTorch index is configured):

```powershell
uv sync --locked --extra models
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
```

Edit `.env` locally. Keep `.env`, raw data, weights, caches and run artifacts out
of Git. The upstream source is an unmodified **pinned Git submodule** under
`third_party/raptor`, not code authored by this team. Use `git clone --recurse-submodules`
when making another checkout. See [method and attribution](docs/method.md).

## 2. Direct Featherless API

`configs/featherless.yaml` uses the direct endpoint documented by
[Featherless](https://featherless.ai/docs/quickstart-guide):

- API key: local `FEATHERLESS_KEY` in `.env`.
- Base: `https://api.featherless.ai/v1`.
- Completion suffix: `/chat/completions`.
- Catalog: `https://api.featherless.ai/v1/models`.
- Reader and summarizer: `zai-org/GLM-5.3-Flash`, temperature 0,
  `reasoning_effort: low`, output cap 512.

GLM defaults to maximum reasoning effort. The config explicitly selects `low`
for both roles after a synthetic pipeline run exhausted a 512-token summary cap.
The cap still includes provider reasoning/output tokens; this setting does not
guarantee every source will fit. See [Featherless model guidance](https://webflowcms.featherless.ai/blog/glm-5-3-flash-is-live-on-featherless).

Use the exact model ID without a `featherless/` prefix. The adapter uses
`OpenAI(...).post('/chat/completions', cast_to=ChatCompletion, body=...)`.
A synthetic direct request returned HTTP 200 and the exact requested model on
2026-11-26. This confirms access for that request; it is not a dataset result.
See the [migration validation record](docs/validation-featherless-2026-11-26.md)
for the initial provider checks. The later [full-pipeline smoke record](docs/smoke-full-pipeline-2026-11-26.md)
verifies real SBERT, clustering, live GLM calls, reporting and resume on synthetic
fixtures; it also records the reasoning-cap issue and explicit `low` setting.
The old projectAAL and DeepSeek configs have been replaced by this config.
Your existing `.env` is retained; only `FEATHERLESS_KEY` is used for inference.

```powershell
# Reads the configured catalog; does not request a completion.
uv run raptor-bench preflight --config configs/featherless.yaml --out runs/featherless-catalog
```

To run an inference preflight, copy the YAML and set its `limits` block to:

```yaml
limits:
  max_calls: 1
  max_input_tokens: 1000
  max_output_tokens: 512
```

```powershell
Copy-Item configs/featherless.yaml configs/local-preflight.yaml
# Edit limits in configs/local-preflight.yaml as shown above, then run:
uv run raptor-bench preflight --config configs/local-preflight.yaml --out runs/featherless-preflight --call
```

For a dataset pilot, copy `configs/featherless.yaml` to
`configs/local-pilot.yaml` and choose separate allowances for indexing and reader
calls. Copy it to `configs/local-final.yaml` after calibration and freeze the
model/settings. Checked-in limits are zero and disable inference.

Limits apply per output directory, across retries/resumes. Preflight and dataset
run directories have separate allowances: budget for their sum. Calls are reserved
before requests, including failures. Input reservations use twice a local cl100k
estimate plus message overhead, not an exact provider billing guarantee. Output
reservations use configured `max_output_tokens`; usage is recorded when returned.
There is no automatic USD ceiling; reservations are not a billing measurement.

401/402/403/other permanent 4xx errors stop immediately. 408/429/5xx and connection
errors have at most three attempts within the configured allowance. Redirects and
SDK automatic retry are disabled. Truncated or empty responses stop explicitly
and are not cached as valid summaries. A changed model/provider requires a new
output directory; old provider caches and partial runs must not be resumed under
the new config.

## 3. Obtain official dataset files

- [QuALITY releases and schema](https://github.com/nyu-mll/quality): use labeled
  **HTML-stripped train and dev** JSONL files, not the hidden-label test set.
- [MuSiQue data](https://github.com/StonyBrookNLP/musique#data): download and unpack
  the official release; use `musique_ans_v1.0_train.jsonl` and
  `musique_ans_v1.0_dev.jsonl`, not MuSiQue-Full.

Place files under `data/raw/`. Downloads are not performed by the benchmark, and
raw bytes must remain unchanged. Check each dataset's license before redistribution.
The source SHA-256 is saved in each manifest. Do not commit dataset text.

## 4. Freeze samples

Example QuALITY protocol (substitute actual official paths):

```powershell
uv run raptor-bench prepare --dataset quality --input data/raw/quality-train.jsonl --split train --role pilot --size 10 --output data/manifests/quality-pilot.json
uv run raptor-bench prepare --dataset quality --input data/raw/quality-train.jsonl --split train --role calibration --size 30 --exclude data/manifests/quality-pilot.json --output data/manifests/quality-calibration.json
uv run raptor-bench prepare --dataset quality --input data/raw/quality-dev.jsonl --split dev --role final --size 100 --exclude data/manifests/quality-pilot.json --exclude data/manifests/quality-calibration.json --output data/manifests/quality-final.json
```

Repeat with `--dataset musique` and its official files; use `--per-group 1` if one
question per context bundle is desired. QuALITY defaults to at most five questions
per article. Sampling uses seed 42 without labels/difficulty; existing manifests
are immutable. Supply `--exclude` for all earlier manifests to enforce group/source
separation. Supplied `--split` must truthfully identify the official input file.

Only sources reach indexing; options reach the reader, but answers, HARD flags,
MuSiQue support flags and decompositions do not. Gold remains in the manifest for
the scorer. Exclusion checks cover identical group/source bundles, not all near-
duplicates or shared individual paragraphs across MuSiQue examples. See the limits
in [the protocol](docs/protocol.md). Do not tune on final predictions.

## 5. Run and resume

First run pilot/calibration to check parsing, token limits, cost and feasibility.
Choose a final configuration before looking at final scores, then run each dataset
in a separate output directory:

```powershell
uv run raptor-bench run --config configs/local-pilot.yaml --manifest data/manifests/quality-pilot.json --out runs/quality-pilot
uv run raptor-bench run --config configs/local-final.yaml --manifest data/manifests/quality-final.json --out runs/quality-final
uv run raptor-bench run --config configs/local-final.yaml --manifest data/manifests/musique-final.json --out runs/musique-final
uv run raptor-bench report --run runs/quality-final
```

Use the same `run` invocation to resume; the manifest/config/source-code fingerprint
must match. API reservations persist. Completed prediction rows are not repeated;
transient exhausted failures stay recorded. A changed protocol needs a new output
directory. After a crash, `.running` may remain: remove it **only after confirming
no process still uses that run**. One process per output directory is supported.

Embedding checkpoints may download on first real run. Their resolved HF commit is
recorded in tree identities. Inputs exceeding SBERT's sequence limit fail instead
of silently truncating. Tree construction is sequential and can dominate API cost;
only the reader-call count is insufficient to budget the run.

## 6. Results and evidence

Each run writes a frozen `run_manifest.json`, `budget.json`, response/tree caches,
`api_events.jsonl`, `tree_stats.jsonl`, `retrieval.jsonl`, `predictions.jsonl`, and,
on completion or explicit `report`, `metrics.json` plus `report.md`.

- QuALITY: strict A-D Accuracy, with HARD subgroup N and score.
- MuSiQue: answer-token F1 (primary), exact match over aliases (secondary).
- Missing/invalid/failed rows stay in the requested denominator with score zero;
  completed-only scores are labeled diagnostics.
- RAPTOR-minus-dense delta has a 95% **group-paired bootstrap** interval (10,000
  resamples); one-group data produce no confidence interval.
- Token usage and warm-query p50/p95 are diagnostic. Cached response times are
  excluded; indexing and API timing are separate. No dollar price is invented.

An incomplete run is explicitly marked incomplete. The code does not generate
human agreement, contamination, or state-of-the-art claims. A synthetic demo
cannot substitute for the required two real-dataset evaluations.

## 7. Validation and contribution

```powershell
uv run ruff check .
uv run ruff format --check .
uv run python -m pytest -q
uv run raptor-bench demo --out runs/synthetic-demo
uv lock --check
uv build
```

Unit tests disable Numba JIT to avoid compiler memory pressure; they still execute
the actual global/local UMAP and GMM code. Real evaluation leaves JIT enabled by
default; if the machine cannot compile it, set `NUMBA_DISABLE_JIT=1` before a run
and report this slower execution mode with the environment.

Tests use synthetic data and mocked HTTP. Research data and credentials are never
required for tests. Before committing, inspect `git diff --cached --name-only`.
Our scope is Lab 03 **section 3.3 item 4**, not a new model-improvement contribution.
RAPTOR's embedding/clustering/summarization method is adapted and attributed; see
`docs/method.md`, `docs/protocol.md`, and upstream's MIT license.
