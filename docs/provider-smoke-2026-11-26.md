# projectAAL provider check - 2026-11-26

This follows the initial validation record. The user authorized smoke testing
`zai-org/GLM-5.3-Flash` and `Qwen/Qwen3.8-27B` using the local
`PROJECTAAL_API_KEY`. No credential value is included in this record.

## Observations

The authenticated catalog request succeeded and returned 16 model aliases.
Neither requested ID appears in that catalog. Relevant listed alternatives are
`featherless/glm-5.3`, `featherless/qwen3-30b` and `featherless/qwen3-235b`.
These are catalog labels; their mapping to the requested checkpoints is not
verified. They were not substituted for the requested models.

| Requested checkpoint | Submitted ID | HTTP result |
| --- | --- | --- |
| zai-org/GLM-5.3-Flash | zai-org/GLM-5.3-Flash | 400, model_not_found |
| zai-org/GLM-5.3-Flash | featherless/zai-org/GLM-5.3-Flash | 400 |
| Qwen/Qwen3.8-27B | Qwen/Qwen3.8-27B | 400, model_not_found |
| Qwen/Qwen3.8-27B | featherless/Qwen/Qwen3.8-27B | 400 |

A fifth request diagnosed the prefixed GLM rejection: the response explicitly
reported `model_not_found`. Requests stopped at permanent HTTP 400 errors; no
retry or model fallback was used. The exact-ID diagnostic requests used the
configured `/v1-chat/completions` route, temperature 0 and a 64-token output cap.
The initial prefixed-ID format requests used a 512-token output cap.

The persistent smoke-test budget records 5 attempts, 352 reserved input tokens
and 1,216 reserved output tokens. These are local reservations, not measured
provider usage or billing. No successful generation or usage report was returned.
Therefore no quality scores or model latency comparison can be reported.
The RAPTOR dataset benchmark was not run.

## Evidence and software validation

Ignored local artifacts under `runs/model-smoke-2026-11-26/`:

- `catalog.json`: authenticated catalog response.
- `exact-model-results.json`: initial prefixed-ID outcomes.
- `model-id-diagnostic.json`: sanitized prefixed-GLM diagnostic.
- `raw-model-id-results.json`: sanitized exact-ID outcomes.
- `exact-model-budget.json`: persistent request reservations.

An SDK compatibility bug was found while reading the catalog: the locked OpenAI
SDK rejected `cast_to=dict`. Using `cast_to=dict[str, object]` fixes parsing.
A mocked regression failed before the fix and passed afterward. The complete
offline suite then passed: **21 tests in 16.80 seconds**. Ruff check and format
check passed. These checks establish software behavior, not model quality.

## Next prerequisite

The gateway must expose the requested checkpoints through confirmed model IDs,
or the user must choose different available checkpoints. The short GLM alias is
not evidence that it serves GLM-5.3-Flash. The initial validation record's SBERT
pagefile limitation also remains unresolved for a full benchmark.
