# Benchmark protocol and cohorts

This file describes the official result rows saved for the Lab 3 report. The scores in `results/summary.csv` and `results/run_registry.json` are copied from existing saved metric files; this cleanup did not run a scorer on official predictions.

## Datasets and evaluated cohorts

| Dataset | Official split | Articles / contexts | Questions | Tree seeds | Report metric |
|---|---|---:|---:|---|---|
| QuALITY v1.0.1 | Development | 18 | 337 (147 HARD) | 42, 43, 44 | Multiple-choice accuracy |
| QASPER v0.3 | Test | 416 papers | 1,451 | 42 | Official Answer F1 |
| NarrativeQA | Test | 130 of 355 stories | 3,863 of 10,557 | 42 | METEOR; BLEU-1/4 and ROUGE-L are also stored |
| LongBench v1 HotpotQA | Test | 200 context bundles | 200 | 42 | Token F1 |
| LongBench v1 2WikiMQA | Test | 200 context bundles | 200 | 42 | Token F1 |

The exact article and question IDs come from [`data/evaluated_cohorts.json`](../data/evaluated_cohorts.json). It points back to the frozen manifests and records the observed NarrativeQA subset. The original manifests remain unchanged. NarrativeQA's 130 completed stories were limited by summarization API cost and were not a prespecified random sample.

## Conditions

| Label | Retrieval | Datasets |
|---|---|---|
| B | BM25 over leaf passages | HotpotQA and 2WikiMQA |
| C | SBERT over leaf passages only | All listed datasets |
| D | SBERT ranking over the RAPTOR tree | All listed datasets |

UnifiedQA v2 T5-3B in FP32 is the reader for the saved comparisons. GLM-5.3-Flash produced tree summaries. The summarizer replacement means the paper comparison is an adapted reproduction. Conditions A and E are present in some auxiliary answer logs but are not included in the official summary table above.

## Saved result rows

| Dataset | B: BM25 | C: leaf-only SBERT | D: RAPTOR | Saved row count |
|---|---:|---:|---:|---:|
| QuALITY overall accuracy | — | 57.86 | 58.85 ± 2.93 | 337 per seed, 3 seeds |
| QuALITY HARD accuracy | — | 52.38 | 53.97 ± 2.58 | 147 per seed, 3 seeds |
| QASPER Answer F1 | — | 35.99 | 36.49 | 1,451 per condition |
| NarrativeQA METEOR | — | 14.96 | 17.36 | 3,863 per condition |
| HotpotQA token F1 | 44.68 | 39.12 | 39.78 | 200 per condition |
| 2WikiMQA token F1 | 37.55 | 43.27 | 40.29 | 200 per condition |

All displayed values are percentages or percentage-point scales as named by their saved evaluator. Exact stored precision and file hashes are in the registry. The table does not add a score for an unrun condition.

## Configuration and effective D policy

The default frozen `config/final.yaml` has SHA-256 `732ea7420795c578df4b241daba11e5f4798b28742012011a55af6f84e7b19a6`. It matches the QuALITY and LongBench answer rows. QASPER rows use resolved config hash `d8253440e25a9c48f5f0fc8c6620615081bd62f402594791c4cbcec412a1f62a`; NarrativeQA rows use `a3b77ce039650aee15a6f26996f2cdcf76d6e726fe6148036d2dfe366f35ab96`. Their exact YAML bytes are preserved in `config/resolved/`; no frozen config was reformatted.

The saved D answer rows record more than one effective policy. Counts below are row metadata, not recomputed performance statistics:

| Dataset | `skip_oversized_nodes_top_100` | `reader_facing_resummary_keep_original_embeddings` |
|---|---:|---:|
| QASPER | 1,447 | 4 |
| NarrativeQA | 3,325 | 538 |
| HotpotQA | 190 | 10 |
| 2WikiMQA | 191 | 9 |

QuALITY's saved answer schema does not include this policy field. Read [`config/benchmark_index.json`](../config/benchmark_index.json) and [`results/run_registry.json`](../results/run_registry.json) for per-run hashes and artifact references.

## Metric implementations

- QuALITY uses the saved strict option mapping and accuracy records, including the HARD subset.
- QASPER uses the pinned official v0.3 evaluator through `scripts/score_paper.py`.
- NarrativeQA uses the repository's recorded tokenization and metric routine. See `scripts/score_paper.py` and the run registry for provenance.
- LongBench token F1 uses the saved BM25/UnifiedQA outputs and the existing `score_router.qa_f1` implementation; do not assume it is interchangeable with other F1 functions.

The scorer commands are optional for a reviewer and were not run on official predictions during cleanup. NarrativeQA subset scoring requires the explicit `--evaluated-cohort data/evaluated_cohorts.json` argument.
