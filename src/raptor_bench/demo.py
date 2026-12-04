"""No-network structural demonstration; never present fixture scores as model quality."""

import re
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer

from .config import Example, Source, TreeConfig
from .indexing import build_tree, make_leaves
from .io import write_json
from .retrieval import retrieve
from .runner import qa_messages
from .scoring import score_answer


class WordTokenizer:
    """Whitespace counter for offline fixtures only, not the research tokenizer."""

    def count(self, text: str) -> int:
        return len(text.split())


class FixtureEncoder:
    """Small TF-IDF fixture encoder. Not a substitute for SBERT in real runs."""

    identity = {"model": "synthetic-tfidf", "revision": "fixture-v1"}

    def __init__(self, texts: list[str]):
        self.vectorizer = TfidfVectorizer().fit(texts)

    def encode(self, texts: list[str]):
        return self.vectorizer.transform(texts).toarray()


def run_demo(out: Path) -> dict:
    """Exercise leaves, parent provenance, all three retrieval modes and strict scoring."""
    source = " ".join(f"Synthetic city {i} has a red library and a blue river." for i in range(18))
    example = Example(
        id="synthetic:1",
        dataset="quality",
        group="fixture",
        question="What color is the synthetic library?",
        sources=[Source(id="s0", text=source)],
        options=["red", "blue", "green", "black"],
        answers=["A"],
    )
    encoder = FixtureEncoder([source, example.question])
    tokenizer = WordTokenizer()
    leaves = make_leaves(example.sources, encoder, tokenizer, 12)
    tree, events = build_tree(
        leaves,
        encoder,
        tokenizer,
        TreeConfig(reduction_dimension=2, chunk_tokens=12),
        lambda text: " ".join(text.split()[:20]),
        42,
        clusterer=lambda values, *_: [
            list(range(i, min(i + 4, len(values)))) for i in range(0, len(values), 4)
        ],
    )
    traces = {}
    for method in ("bm25", "dense", "raptor"):
        context, trace = retrieve(example.question, tree, method, encoder, tokenizer, 100)
        traces[method] = {
            "context": context,
            "retrieval": trace,
            "prompt": qa_messages(example, context),
            "fixed_fixture_prediction": score_answer('{"answer":"A"}', example),
        }
    result = {
        "evidence": "SYNTHETIC SOFTWARE DEMO ONLY - NOT MODEL PERFORMANCE",
        "tokenizer": "whitespace-fixture",
        "embedding": encoder.identity,
        "leaf_count": len(leaves),
        "summary_count": len(tree) - len(leaves),
        "tree": [n.to_dict() for n in tree],
        "events": events,
        "methods": traces,
    }
    write_json(out / "synthetic_demo.json", result)
    return {k: result[k] for k in ("evidence", "leaf_count", "summary_count")}


def words(text: str) -> list[str]:
    """Expose a deterministic fixture tokenizer for tests."""
    return re.findall(r"\w+", text.lower())
