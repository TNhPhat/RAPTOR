"""Common prefix packing for lexical, leaf-only, and all-layer retrieval."""

import re

import numpy as np
from rank_bm25 import BM25Okapi

from .indexing import Node


def render(nodes: list[Node]) -> str:
    """Render stable node labels and separators, included in the context budget."""
    return "\n\n".join(f"[{n.id}]\n{n.text}" for n in nodes)


def retrieve(question: str, nodes: list[Node], method: str, encoder, tokenizer, budget: int):
    """Rank candidates then stop at the first overflowing node, without skip-packing."""
    candidates = nodes if method == "raptor" else [n for n in nodes if n.layer == 0]
    if not candidates:
        raise ValueError("No retrieval candidates")
    if method == "bm25":
        tokens = [re.findall(r"\w+", n.text.lower()) or [""] for n in candidates]
        scores = BM25Okapi(tokens).get_scores(re.findall(r"\w+", question.lower()))
    elif method in {"dense", "raptor"}:
        query = encoder.encode([question])[0]
        vectors = np.asarray([n.embedding for n in candidates])
        scores = (vectors @ query) / np.maximum(
            np.linalg.norm(vectors, axis=1) * np.linalg.norm(query), 1e-12
        )
    else:
        raise ValueError("Unknown retrieval method")
    ranking = sorted(zip(candidates, scores, strict=True), key=lambda x: (-x[1], x[0].id))
    selected, trace = [], []
    for node, score in ranking:
        if tokenizer.count(render([*selected, node])) > budget:
            break
        selected.append(node)
        trace.append(
            {
                "id": node.id,
                "layer": node.layer,
                "score": float(score),
                "source_ids": node.source_ids,
                "children": node.children,
            }
        )
    context = render(selected)
    return context, {
        "nodes": trace,
        "context_tokens": tokenizer.count(context),
        "candidate_count": len(candidates),
        "empty": not selected,
    }
