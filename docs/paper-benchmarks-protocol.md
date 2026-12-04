# QASPER and NarrativeQA: frozen source and evaluation protocol

Status: dataset selection frozen; model runs and scores have not started.

## Target comparison

The controlled comparison holds the SBERT retriever and UnifiedQA-3B reader fixed. C searches leaf chunks; D searches all RAPTOR tree layers. The paper reports QASPER Answer F1 of 36.23 (C) and 36.70 (D) in Table 2, and NarrativeQA METEOR of 18.15 (C) and 19.20 (D) in Table 1. NarrativeQA's Table 1 also reports ROUGE-L, BLEU-1, and BLEU-4; retain these metrics in the run output. Do not use router or oracle scores for this comparison.

Sources: [RAPTOR paper](https://proceedings.iclr.cc/paper_files/paper/2024/file/8a2acd174940dbca361a6398a4f9df91-Paper-Conference.pdf), [QASPER release](https://huggingface.co/datasets/allenai/qasper/blob/main/qasper.py), [NarrativeQA source](https://github.com/google-deepmind/narrativeqa), [NYU full-story snapshot](https://cs.nyu.edu/~kcho/NarrativeQA/).

## Frozen data selection

[`data/paper_benchmarks_manifest.json`](../data/paper_benchmarks_manifest.json) records source SHA-256 hashes, the selection seed, pilot IDs, every report document and question ID, and each selected NarrativeQA story's hash. Recreate it with `uv run python scripts/freeze_paper_benchmarks.py --repo . --out data/paper_benchmarks_manifest.json` after placing the named archives in the ignored `data/upstream/` directory. The script refuses to overwrite a different manifest.

| Dataset | Development pilot | Final report cohort | Source and task |
|---|---:|---:|---|
| QASPER v0.3 | 3 dev papers, 9 questions | All 416 test papers, 1,451 questions | Official full-text paper QA |
| NarrativeQA-Story | 3 valid stories, 90 questions | All 355 test stories, 10,557 questions | Official QA metadata paired with dated full stories |

Pilot IDs are sampled from sorted official document IDs with Python `Random(42)` without consulting answers. Every question under a selected document is included. The report cohorts are the complete official test splits. NarrativeQA has no source question ID; the manifest assigns `{document_id}:qaps-row-{one_based_CSV_row_number}` against the pinned `qaps.csv` bytes. The planned tree seed for these two cohorts is 42. A change to the cohort, seed, source, or scorer requires a new manifest/protocol version before viewing report scores.

QASPER's official test archive includes the standalone `qasper_evaluator.py`; its SHA-256 is recorded in the manifest. The upstream test README says to access test labels only to evaluate a finalized model. The freeze script reads test document and question IDs, not answer content for selection or model input. Score Answer F1 with the official evaluator after predictions are complete. QASPER Evidence F1 is outside this controlled answer comparison.

NarrativeQA's pinned `documents.csv` and `qaps.csv` provide the official splits and reference answers. The `.content` files are from the NYU download snapshot dated 2017-12-20. All 1,572 document IDs, including the 355 test IDs, have nonempty full-story files. One train story (`37c11f984cb14401d85abfc20e8305ca7a472c9f`) differs from the metadata size by more than 10%; it is outside the selected pilot and report cohorts. The exact text snapshot used by RAPTOR is not identified in the paper, so numerical agreement with its NarrativeQA scores is not guaranteed. Use NarrativeQA-Story full text, never the Wikipedia summaries.

## Fixed model comparison and remaining preparation

Reuse `config/final.yaml` as the model-parameter reference: 100-token chunks, pinned SBERT, seeded UMAP/GMM, GLM-5.3-Flash summaries, collapsed-tree retrieval, 400-token context and 512-token UnifiedQA FP32 input. Both C and D must use identical source text, reader checkpoint, question IDs and token packing. GLM replaces the paper's GPT-3.5-turbo summarizer, so report the run as an adapted reproduction. Keep a dataset-specific config hash rather than changing the existing `v-frozen` artifact or claiming its quality manifest covers these datasets.

Before the pilot, implement and pin the QASPER full-text/caption ordering and NarrativeQA raw-story cleaning/boundary rules; store their code revisions and resulting document hashes. Do not compute final scores until these formats and the evaluator are fixed. The paper does not identify every dataset split, source-text snapshot, API snapshot, or random seed behind its reported rows; the choices above make this run reproducible but do not establish exact historical equivalence.

NarrativeQA scoring must reproduce the paper's Appendix H modifications: BLEU smoothing, uniform `(0.25, 0.25, 0.25, 0.25)` BLEU-4 weights, and tokenization before METEOR mapping. The paper does not identify the smoothing function precisely; record the chosen implementation/version and any remaining scoring uncertainty. Preserve raw generated answers and all references, and score separately from inference.

## Acceptance checks for this freeze

- Official QASPER archives and NarrativeQA metadata/story archive pass full extraction and SHA-256 checks.
- The manifest resolves each selected ID to one source document, and each question belongs to its declared split.
- Pilot and report cohorts are disjoint; all report questions are present; no reference answers or story text are committed.
- `data/manifest.json` and `config/final.yaml` remain byte-for-byte unchanged.
