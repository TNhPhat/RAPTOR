# Method, provenance and intentional differences

Reference: Sarthi et al., RAPTOR, ICLR 2024.
Paper: https://proceedings.iclr.cc/paper_files/paper/2024/file/8a2acd174940dbca361a6398a4f9df91-Paper-Conference.pdf
Upstream: https://github.com/parthsarthi03/raptor
Pinned commit: 7da1d48a7e1d7dec61a63c9d9aae84e2dfaa5767

The unmodified upstream source is retained as a Git submodule, including its MIT
license. `src/raptor_bench/indexing.py` adapts global/local UMAP + GMM/BIC soft
clustering and recursive cluster summarization from upstream `cluster_utils.py`
and `cluster_tree_builder.py`. This is adapted research code, not an independently
invented algorithm. We do not import upstream's package at runtime: its eager
imports/default providers and old dependency pins are unsuitable for this benchmark.

## Kept

- Sentence-level approximately 100-token leaves; SBERT embeddings.
- Global/local dimensionality reduction, BIC-selected soft Gaussian mixtures.
- Recursive abstractive summaries re-embedded alongside original leaves.
- All-layer cosine retrieval and a common prefix context budget.
- Fixed reader and input manifests across retrieval conditions.

## Changed and reported

- Explicit seeded UMAP/GMM; sequential requests for quota and reproducibility.
- Preserved punctuation and source offsets; oversized sentences split at Unicode
  character boundaries. Upstream's splitter drops delimiters and handles long
  phrases differently.
- Missing soft memberships fall back to argmax, rather than losing the node.
- Oversized clusters are partitioned deterministically under the summary input
  limit; we do not repeat potentially non-progressing recursive reclustering.
- Tree construction stops without parent calls when clustering would not reduce
  node count. Small groups stop at `reduction_dimension + 1` nodes, as upstream.
- Local GMM/UMAP settings and covariance regularization are explicit; no fine-tuning.
- Direct Featherless `zai-org/GLM-5.3-Flash` replaces the GPT summarizer/readers.
  The same model/settings are used across all retrieval conditions. Output schema
  and token caps differ; tokenizer budgeting includes node labels and separators.
- JSON caches replace untrusted pickle. Cache identities include code fingerprint,
  resolved embedding revision, sources, summarizer settings, tree settings and seed.
- Adapter errors propagate instead of being converted to empty strings. Empty or
  truncated summaries do not replace an index cache.

`runner.py` indexes only sources, never QA answers. MuSiQue titles are prepended to paragraph text before chunking, so offsets refer
to that prepared source string; original JSONL hashes remain unchanged. All
retrievers receive the same prepared sources. MuSiQue context bundles are
indexed independently; supporting labels/decompositions are discarded by the
loader. Context bundles and QuALITY documents are not mixed into a global index.

## Scoring provenance

Answer F1 uses SQuAD-style lowercasing, ASCII punctuation/article removal and
multiset token overlap, maximized over references/aliases. This follows the answer
metric used in MuSiQue; it is a small standalone implementation, not the complete
MuSiQue evaluation pipeline. We do not claim supporting-fact or sufficiency scores.
Reference: https://github.com/StonyBrookNLP/musique/tree/main/metrics

No MMR improvement is included: the assigned work is comparable evaluation plus
an additional dataset. No score in tests/demo is research evidence.
