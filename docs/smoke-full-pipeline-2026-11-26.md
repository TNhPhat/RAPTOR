# Live full-pipeline smoke - 2026-11-26

Status: passed on invented fixtures using real SBERT and live Featherless.
This is software integration evidence, not performance on QuALITY or MuSiQue.
No research result or reproduction claim follows from these tiny fixtures.

## Execution and configuration

The real CLI prepared two frozen official-compatible JSONL fixture manifests:
2 QuALITY-format questions on one article, and 1 MuSiQue-format question on one
paragraph bundle. All source text, questions and gold labels are synthetic.

The CLI then executed source loading, cl100k tokenization, SBERT embeddings,
actual global/local UMAP and GMM/BIC clustering, GLM summary generation, summary
re-embedding, BM25/dense/all-layer RAPTOR retrieval, live GLM QA, scoring and reports.
No model, API, tokenizer, clustering or answer was replaced with a fixture stub.

- Embedding: `sentence-transformers/multi-qa-mpnet-base-cos-v1`, CPU, 768 dimensions.
- Snapshot: `d51b22a1dfa8184e9258074e56e2875e50612dca` from the local cache.
- Reader/summarizer: `zai-org/GLM-5.3-Flash`, direct Featherless, temperature 0,
  explicit `reasoning_effort: low`, output cap 512.
- Smoke overrides: chunk size 60 tokens, reduction dimension 2, max clusters 3,
  max layers 2, summary input cap 240 tokens, retrieval context cap 700 tokens.
- Seed 42; one numeric thread; `NUMBA_DISABLE_JIT=1`. Clustering mathematics ran
  without native JIT compilation. `USE_TF=0`, `USE_FLAX=0`, cached HF files offline.
- Each final run allowed at most 12 calls, 40,000 reserved input tokens and 6,144
  reserved output tokens. Checked-in inference budgets remain zero.

These overrides trigger real clustering on tiny inputs; they are not the frozen
100-question research protocol. Parent construction stopped after one summary
layer because the next layer had too few nodes; deeper trees were not exercised.

## Final matched runs

| Fixture format | Questions | Real leaves | GLM summaries | Valid predictions | Live calls | Reported input/output tokens |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| QuALITY | 2 | 8 | 3 | 6/6 | 9 | 4,009 / 444 |
| MuSiQue | 1 | 9 | 2 | 3/3 | 5 | 2,291 / 461 |

Each method completed all 3 requested synthetic questions across the two runs,
with no invalid or missing final predictions. Fixture scores were 1.0 for all
methods (QuALITY Accuracy; MuSiQue answer F1/EM). The fixtures are trivial and have
one group per format, so these scores do not compare retrieval quality or support
statistical conclusions. The paired interval is correctly absent for one group.

An independent artifact verifier checked exact source offsets, parent/child source
provenance, pinned real embedding identity/dimensions, nonempty retrieval within
the cap, returned model IDs, strict JSON validity, and complete reports. RAPTOR
retrieval actually selected parent summaries, not just leaves.

The completed QuALITY-format run was resumed through the same CLI. SHA-256 checks
confirmed unchanged predictions, API events, budget, tree cache, retrieval traces
and tree statistics: **zero new API calls**. Explicit report regeneration succeeded
for both formats.

## Failure exposed and config fix

The initial default-reasoning QuALITY-format run passed. The initial MuSiQue-format
run stopped during summarization: the last response used all 512 output tokens
and was rejected by the incomplete-response guard. This is consistent with output
truncation; the old event format did not retain the finish reason. The rejected
completion was not accepted as a valid tree or scored prediction.

Featherless documents that this model defaults to `reasoning_effort: max` and
supports `low`, `high`, and `max`:
https://webflowcms.featherless.ai/blog/glm-5-3-flash-is-live-on-featherless

The checked-in config now selects `low` explicitly for both roles. Both fixtures
were rerun in fresh directories under that matched config; no old provider/config
cache was copied or relabeled. This resolves the observed fixture failure but
does not guarantee that a 512-token cap fits every research source.

The entire smoke session used **25 API requests**, including 11 initial/default
reasoning requests and 14 requests in the final matched runs. Provider-reported
usage totals were 10,759 input and 3,113 output tokens (13,872 total). Reservations
and reported usage are distinct; no dollar bill is inferred.

## Evidence and checks

All fixtures, manifests, config snapshots, code/model hashes, logs, traces and
responses remain ignored local artifacts under:
`runs/live-pipeline-smoke-2026-11-26/`.

- Final runs: `quality-low/` and `musique-low/`, including `metrics.json` and `report.md`.
- `verification.json`: complete independent checks and session usage.
- `resume-verification.json`: unchanged-artifact hashes and resume result.
- `REPRODUCE.md`: exact environment and CLI commands.
- Initial `quality/` and stopped `musique/`: retained calibration evidence.

The direct-provider regression cases passed: 2 passed, 21 deselected. Local links
and `git diff --check` were checked. Runtime source files were unchanged in this
smoke task; the previously passed broader software suite was not rerun.

The earlier SBERT pagefile failure did not recur in these runs. This demonstrates
successful loading and tiny inference under the recorded environment, not that
larger research runs will fit available memory. Official datasets, larger trees
and final research evaluation remain untested by this smoke.

Runner environment: Python 3.12.12; numpy 2.5.5, openai 2.54.0, scikit-learn 1.9.1. Runner source commit: `29c668d7d57769d0d7f0257ef69c2735a6b25c9f`.
