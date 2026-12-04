"""Reference-based answer metrics and cluster-paired bootstrap; no LLM judge."""

import json
import re
import string
from collections import Counter

import numpy as np


def normalize(text: str) -> str:
    """SQuAD-style English answer normalization, used by MuSiQue answer scoring."""
    text = text.lower().translate(str.maketrans("", "", string.punctuation))
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", text).split())


def answer_f1(prediction: str, gold: str) -> float:
    """Multiset token F1 in [0,1]; two empty normalized answers match exactly."""
    predicted, reference = normalize(prediction).split(), normalize(gold).split()
    if not predicted or not reference:
        return float(predicted == reference)
    overlap = sum((Counter(predicted) & Counter(reference)).values())
    return 2 * overlap / (len(predicted) + len(reference))


def score_answer(raw: str, example) -> dict:
    """Strict JSON answer schema; invalid output scores zero and remains visible."""
    try:
        value = json.loads(raw)
        if not isinstance(value, dict) or set(value) != {"answer"}:
            raise ValueError("Invalid schema")
        answer = value["answer"]
        if not isinstance(answer, str) or not answer.strip():
            raise ValueError("Missing answer")
        if example.dataset == "quality":
            if answer not in list("ABCD"):
                raise ValueError("Expected A-D")
            score = float(answer == example.answers[0])
            return {"answer": answer, "valid": True, "score": score, "em": score}
        return {
            "answer": answer,
            "valid": True,
            "score": max(answer_f1(answer, gold) for gold in example.answers),
            "em": float(any(normalize(answer) == normalize(g) for g in example.answers)),
        }
    except (ValueError, TypeError):
        return {"answer": None, "valid": False, "score": 0.0, "em": 0.0}


def paired_interval(rows: list[dict], seed: int = 42, samples: int = 10000) -> dict:
    """Bootstrap group clusters for paired RAPTOR-minus-dense mean scores.

    Rows contain group,dense,raptor. Requires at least two independent groups;
    returns no interval otherwise, rather than fabricated zero-width certainty.
    """
    grouped = {}
    for row in rows:
        grouped.setdefault(row["group"], []).append(row["raptor"] - row["dense"])
    groups = [np.asarray(grouped[key]) for key in sorted(grouped)]
    delta = float(np.mean([value for group in groups for value in group])) if groups else None
    result = {"delta": delta, "groups": len(groups), "ci95": None, "resamples": samples}
    if len(groups) >= 2:
        rng = np.random.default_rng(seed)
        sums = np.asarray([g.sum() for g in groups])
        sizes = np.asarray([len(g) for g in groups])
        indices = rng.integers(0, len(groups), (samples, len(groups)))
        estimates = sums[indices].sum(axis=1) / sizes[indices].sum(axis=1)
        result["ci95"] = np.quantile(estimates, [0.025, 0.975]).tolist()
    return result
