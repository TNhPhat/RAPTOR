# Frozen evaluation protocol - Lab 03 section 3.3 item 4

The `v-frozen` experiment uses GLM-5.3-Flash for tree summaries, UnifiedQA v2 T5-3B
FP32 for answers, and a 400-token retrieval context budget. Its report records
QuALITY results, the router threshold, and LongBench coverage.
[Frozen benchmark report and protocol](../reports/2026-11-28/README.md)

The following sections record the earlier GLM reader protocol and the shared data
preparation rules.

## Requirement mapping

1. Comparable evaluation: QuALITY, SBERT leaves vs RAPTOR all layers, fixed reader,
   source chunks and 2,000-token context. Reference question: RAPTOR paper Table 2
   compares the same tree contribution with UnifiedQA. Replacement reader and
   subsets mean our scores are not numerically equivalent to the published scores.
2. Additional evaluation: LongBench v1 HotpotQA and 2WikiMQA with their supplied
   multi-document contexts. MuSiQue-Ans uses a separate manifest workflow.
3. Report adaptations, quantitative results, errors and protocol differences.

## Frozen choices

- QuALITY validation uses 18 official train articles. Reporting uses 18 official
  dev articles. Seed 42 samples sorted eligible article IDs independently in each
  split and keeps all questions from both writers. The report pool excludes
  article IDs and exact texts present in train. Validation selects configurations.
- LongBench supplies both tasks under its test split. Each report cohort contains
  all 200 examples. The grouping key is a SHA-256 of the context bundle.
- BM25, SBERT-only and RAPTOR with the same primary reader. Do not change reader
  or model settings for a single method. Use direct Featherless
  `zai-org/GLM-5.3-Flash` with explicit `reasoning_effort: low` for both the
  reader and summarizer. Additional model comparisons must repeat all retrieval
  conditions on the same frozen questions.
- Fit indexing independently per source, including evaluation source documents;
  this is unsupervised access to the supplied evidence, not fitting to gold labels.
- Summary model/config fixed before final; both dense and RAPTOR use identical
  source leaf chunks. Do not select manifests based on model success.
- Context budget includes labels/separators. All methods stop at first overflow;
  shorter later nodes are not inserted to improve a favored method.

## Metrics and inference limits

QuALITY Accuracy and per-dataset LongBench and MuSiQue Answer F1/EM are separate
tables. Confidence intervals
resample groups, not API repeats. Report requested/completed/invalid/missing, HARD
sample count, usage, indexing calls/time, and query latency. A small sample has wide
uncertainty; API temperature zero does not imply determinism. No hypothesis test or
statistical significance is claimed by this version; paired bootstrap CI is provided.

The frozen manifest records the archive revisions, original member hashes,
payload hashes and the mapping from groups to question IDs. The loader checks
every selected file and ID against the manifest. Exact-match checks cover textual
duplicates across the QuALITY train and report pools. Near-duplicates, shared
paragraphs across bundles and pretraining exposure are outside those checks.

## Before a paid run

Verify the direct Featherless endpoint (`https://api.featherless.ai/v1`), model
catalog and plan access, `/chat/completions` route, decoding fields, context cap,
reasoning mode and provider usage reporting. Set per-run call/token reservations plus an
account credit limit where available. Their sum across runs determines exposure.
One successful catalog query is not proof a model is permitted for inference.

API caps default to zero. No key is committed. Cached generation is only reused
for identical request config and input hash; source-only tree cache is shared by
questions with identical source bundles within a run. A change to code/config/data
requires a new run; partial results are retained, never silently turned into full
benchmark claims.

## Handoff

Deliver code/lockfile, manifests, exact config/model versions, source traces,
metrics/report, and 6-10 error examples covering RAPTOR wins and losses. Report
negative results honestly. Research data/model outputs stay local until reviewed
for licensing and privacy before sharing with the group.
