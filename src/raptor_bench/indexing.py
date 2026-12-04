"""Adapted RAPTOR indexing, based on upstream cluster_utils and tree builder.

Reference: third_party/raptor at 7da1d48 (MIT). See docs/method.md for
intentional differences: seeded UMAP, preserved punctuation, bounded oversized
clusters, sequential calls, explicit errors, and JSON instead of pickle.
"""

import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Protocol

import numpy as np
from sklearn.mixture import GaussianMixture

from .config import Source, TreeConfig


class Encoder(Protocol):
    identity: dict

    def encode(self, texts: list[str]) -> np.ndarray: ...


class Tokenizer:
    """Count exact cl100k tokens; the encoding may download once on first use."""

    def __init__(self):
        import tiktoken

        self.encoding = tiktoken.get_encoding("cl100k_base")

    def count(self, text: str) -> int:
        return len(self.encoding.encode(text, disallowed_special=()))


class SBERTEncoder:
    """Run a pinned/resolved SBERT checkpoint; reject silently truncated inputs."""

    def __init__(self, model: str, revision: str, device: str):
        from huggingface_hub import snapshot_download
        from sentence_transformers import SentenceTransformer

        # Resolve before loading so a moving branch cannot silently change weights.
        # New Transformers versions no longer always expose config._commit_hash.
        snapshot = Path(snapshot_download(model, revision=revision, allow_patterns=["config.json"]))
        resolved = snapshot.name
        if not re.fullmatch(r"[0-9a-f]{40}", resolved):
            raise ValueError("Cannot resolve embedding checkpoint commit; use a HF revision")
        self.model = SentenceTransformer(model, revision=resolved, device=device)
        self.identity = {"model": model, "requested_revision": revision, "resolved": resolved}

    def encode(self, texts: list[str]) -> np.ndarray:
        for text in texts:
            if len(self.model.tokenizer.encode(text)) > self.model.max_seq_length:
                raise ValueError("Embedding input exceeds SBERT limit; reduce chunk/summary length")
        return np.asarray(
            self.model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        )


@dataclass
class Node:
    id: str
    text: str
    embedding: list[float]
    layer: int
    children: list[str] = field(default_factory=list)
    source_ids: list[str] = field(default_factory=list)
    start: int | None = None
    end: int | None = None

    def to_dict(self) -> dict:
        """Return a JSON-compatible record including source and layer trace."""
        return asdict(self)


def chunks(text: str, tokenizer, limit: int) -> list[tuple[int, int]]:
    """Partition text into source-resolving spans, preserving sentence punctuation.

    Long sentences are split at Unicode character boundaries to stay within the
    token limit. Whitespace-only spans are omitted; all other characters survive.
    """
    if limit < 1:
        raise ValueError("Chunk limit must be positive")
    boundaries = [m.end() for m in re.finditer(r"(?<=[.!?])\s+|\n+", text)]
    boundaries = sorted(set([*boundaries, len(text)]))
    output, start = [], 0
    while start < len(text):
        fits = [
            end for end in boundaries if end > start and tokenizer.count(text[start:end]) <= limit
        ]
        if fits:
            end = max(fits)
        else:
            low, high = start + 1, len(text)
            end = start
            while low <= high:
                middle = (low + high) // 2
                if tokenizer.count(text[start:middle]) <= limit:
                    end, low = middle, middle + 1
                else:
                    high = middle - 1
            if end == start:
                raise ValueError("A source character exceeds the token budget")
        if text[start:end].strip():
            output.append((start, end))
        start = end
    return output


def make_leaves(sources: list[Source], encoder: Encoder, tokenizer, limit: int) -> list[Node]:
    """Embed source spans without receiving questions or answer labels."""
    spans = [(s, a, b) for s in sources for a, b in chunks(s.text, tokenizer, limit)]
    if not spans:
        raise ValueError("No nonblank source chunks")
    texts = [s.text[a:b] for s, a, b in spans]
    vectors = encoder.encode(texts)
    return [
        Node(f"leaf-{i}", text, vector.tolist(), 0, source_ids=[source.id], start=a, end=b)
        for i, ((source, a, b), text, vector) in enumerate(zip(spans, texts, vectors, strict=True))
    ]


def semantic_clusters(vectors: np.ndarray, config: TreeConfig, seed: int) -> list[list[int]]:
    """Seeded global/local UMAP plus soft GMM/BIC, adapted from upstream RAPTOR.

    Small groups stay together. Probabilities below all membership thresholds
    fall back to argmax so no source is silently lost.
    """
    import umap

    def partition(values, local=False):
        n = len(values)
        if n <= config.reduction_dimension + 1:
            return [list(range(n))]
        dimensions = min(config.reduction_dimension, n - 2)
        neighbors = min(n - 1, 10 if local else max(2, int((n - 1) ** 0.5)))
        reduced = umap.UMAP(
            n_components=dimensions,
            n_neighbors=neighbors,
            metric="cosine",
            random_state=seed,
            init="random",
            n_jobs=1,
        ).fit_transform(values)
        models = [
            GaussianMixture(n_components=k, random_state=seed, reg_covar=1e-5).fit(reduced)
            for k in range(1, min(config.max_clusters, n))
        ]
        model = min(models, key=lambda m: m.bic(reduced))
        probabilities = model.predict_proba(reduced)
        memberships = [
            np.flatnonzero(p > config.membership_threshold).tolist() or [int(np.argmax(p))]
            for p in probabilities
        ]
        return [
            [i for i, labels in enumerate(memberships) if k in labels]
            for k in range(model.n_components)
        ]

    result = []
    for global_group in partition(vectors):
        if not global_group:
            continue
        for local_group in partition(vectors[global_group], local=True):
            if local_group:
                result.append([global_group[i] for i in local_group])
    return result


def build_tree(
    leaves: list[Node],
    encoder: Encoder,
    tokenizer,
    config: TreeConfig,
    summarize,
    seed: int,
    clusterer=semantic_clusters,
) -> tuple[list[Node], list[dict]]:
    """Build parent layers sequentially with bounded clusters and recorded stops.

    Reuses caller-owned leaves unchanged. Summary/embedding failures propagate;
    incomplete trees must not replace a cache artifact.
    """
    all_nodes, current, events = list(leaves), list(leaves), []
    for layer in range(1, config.max_layers + 1):
        if len(current) <= config.reduction_dimension + 1:
            events.append({"layer": layer, "stop": "too_few_nodes"})
            break
        clusters = clusterer(np.asarray([n.embedding for n in current]), config, seed)
        groups = []
        for cluster in clusters:
            group = []
            for index in sorted(set(cluster)):
                node = current[index]
                if tokenizer.count(node.text) > config.cluster_tokens:
                    raise ValueError("Node exceeds summary input cap")
                proposed = [*group, node]
                if (
                    group
                    and tokenizer.count("\n\n".join(n.text for n in proposed))
                    > config.cluster_tokens
                ):
                    groups.append(group)
                    group = []
                group.append(node)
            if group:
                groups.append(group)
        if not groups or len(groups) >= len(current):
            events.append({"layer": layer, "stop": "no_compression"})
            break
        parents = []
        for group in groups:
            summary = summarize("\n\n".join(n.text for n in group))
            if not isinstance(summary, str) or not summary.strip():
                raise ValueError("Empty summary; source tree not cached")
            parents.append(
                Node(
                    f"summary-{layer}-{len(parents)}",
                    summary,
                    encoder.encode([summary])[0].tolist(),
                    layer,
                    children=[n.id for n in group],
                    source_ids=sorted({s for n in group for s in n.source_ids}),
                )
            )
        events.append({"layer": layer, "nodes": len(parents)})
        all_nodes.extend(parents)
        current = parents
    return all_nodes, events
