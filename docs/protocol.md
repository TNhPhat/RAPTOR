# Frozen evaluation protocol - Lab 03 section 3.3 item 4

Status: end-to-end synthetic smoke passed with real SBERT and live Featherless
GLM; see `smoke-full-pipeline-2026-11-26.md`. Real dataset evaluation still requires
a deliberate allowance, an authenticated pilot and sufficient resources for the
larger workload; no research scores have been measured.

## Requirement mapping

1. Comparable evaluation: QuALITY, SBERT leaves vs RAPTOR all layers, fixed reader,
   source chunks and 2,000-token context. Reference question: RAPTOR paper Table 2
   compares the same tree contribution with UnifiedQA. Replacement reader and
   subsets mean our scores are not numerically equivalent to the published scores.
2. Additional dataset: MuSiQue-Ans multi-hop QA on a paragraph bundle, not one of
   RAPTOR's original NarrativeQA/QASPER/QuALITY datasets.
3. Report adaptations, quantitative results, errors and protocol differences.

## Frozen choices

- 10 pilot questions per dataset from train, 30 calibration from train; group/source
  disjoint via excluded manifests. Pilot is debugging, calibration is configuration
  selection, not model weight training.
- 100 final questions per dataset from labeled official dev, selected with seed 42.
  QuALITY max five per article; MuSiQue group by identical context bundle.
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

QuALITY Accuracy and MuSiQue Answer F1/EM are separate tables. Confidence intervals
resample groups, not API repeats. Report requested/completed/invalid/missing, HARD
sample count, usage, indexing calls/time, and query latency. A small sample has wide
uncertainty; API temperature zero does not imply determinism. No hypothesis test or
statistical significance is claimed by this version; paired bootstrap CI is provided.

Manifests record source hashes, source split supplied by the user and exclusions.
Verify that the actual official file matches `--split`. The loader cannot prove the
filename/source split, near-duplicate independence, latent question-family
independence or absence of pretraining contamination. Shared MuSiQue paragraphs
may remain; bundle grouping is weaker than a full source-overlap component split.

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
