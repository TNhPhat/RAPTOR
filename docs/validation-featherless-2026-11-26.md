# Direct Featherless migration validation - 2026-11-26

Scope: replace projectAAL/DeepSeek setup with direct Featherless inference for
Lab 03 section 3.3 item 4. Earlier dated validation records remain historical.

## Configuration

- Config: `configs/featherless.yaml`; replaces the two previous provider configs.
- Base URL: `https://api.featherless.ai/v1`.
- Completion route: `/chat/completions`; catalog route: `/v1/models`.
- Credential reference: `FEATHERLESS_KEY` from local `.env`.
- Reader and summarizer: `zai-org/GLM-5.3-Flash`, temperature 0, output cap 512.
- Checked-in inference allowances remain zero. Local run allowances are explicit.
- Existing `.env` and ignored historical runs were retained. The env template now
  contains a Featherless placeholder; no credential value is recorded here.

Provider documentation: https://featherless.ai/docs/quickstart-guide

## Live checks

The documented CLI catalog preflight completed with the checked-in config and
read the key through the CLI dotenv loader. The catalog returned 50 models and
included the exact requested ID. No completion was requested by that preflight.

Two synthetic requests then exercised the production `Gateway.complete`, cl100k
tokenizer, reader prompt and summary prompt. Both responses identified the exact
requested model, returned HTTP 200 and finished with `stop`.

| Synthetic check | Observed output | Input/output tokens | Request time |
| --- | --- | --- | --- |
| Multiple-choice reader | Valid JSON `{"answer":"A"}`, matching fixture answer | 108 / 38 | 1.209 s |
| Source-only summary | Nonempty summary retaining city, red door, 2012 and 400 books | 74 / 193 | 4.391 s |

These two single-request timings are observations, not a latency benchmark. This
is provider/prompt verification on invented text, not QuALITY/MuSiQue performance.
Local usage records report 182 input and 231 output tokens across these requests;
local reservations differ from provider-reported usage.

Ignored evidence:

- `runs/featherless-migration-catalog/preflight.json`.
- `runs/featherless-benchmark-prompts-2026-11-26/results.json`.
- That prompt run's `budget.json`, `api_events.jsonl` and response caches.

## Offline checks

- Two migration regression cases failed before implementation (old default key
  and missing direct-provider config); both passed after migration.
- Complete offline suite: **23 passed in 18.01 s**. Existing mocked full-run and
  resume coverage passed, alongside routing, key isolation and zero-budget guards.
- Ruff check and format check passed.
- `uv lock --check` and `uv build` passed.
- Wheel inspection found the updated provider defaults and CLI, without env,
  private data, run output or local config files.
- Offline CLI demo: 18 synthetic leaves and 7 synthetic summaries.
- `git diff --check` passed.

## Remaining evaluation work

No real dataset benchmark or reproduction score has been produced. The previous
SBERT CPU loading attempt failed with Windows error 1455 (paging file too small);
this migration did not retry or resolve that machine-resource limitation. Do not
resume old provider runs with the new config: create a new output directory so
provider settings, code fingerprints and reservations remain attributable.
