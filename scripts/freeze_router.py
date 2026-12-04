"""Freeze the C-to-D routing threshold from the three validation runs only."""

import argparse
import hashlib
import math
from pathlib import Path

from raptor_bench.io import read_json, read_jsonl, write_json

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("validation_pairs", type=Path)
parser.add_argument("config", type=Path)
parser.add_argument("output", type=Path)
args = parser.parse_args()
config_sha256 = hashlib.sha256(args.config.read_bytes()).hexdigest()
rows = read_jsonl(args.validation_pairs)
keys = {(row["tree_seed"], row["article_id"], row["question_id"]) for row in rows}
if len(rows) != 927 or len(keys) != 927 or {key[0] for key in keys} != {42, 43, 44}:
    raise ValueError("Expected 309 distinct validation questions for each of three seeds")
if len({key[1:] for key in keys}) != 309 or any(
    row["cohort"] != "quality/validation" or row["config_sha256"] != config_sha256 for row in rows
):
    raise ValueError("Validation provenance does not match the frozen configuration")
cases = [
    (row["C"]["generated_mean_log_probability"], row["C"]["correct"], row["D"]["correct"])
    for row in rows
]
if not all(math.isfinite(score) and type(c) is bool and type(d) is bool for score, c, d in cases):
    raise ValueError("Missing finite C score or paired labels")
scores = sorted({score for score, _, _ in cases})


def measure(threshold):
    correct = sum(d if score < threshold else c for score, c, d in cases)
    routed_to_d = sum(score < threshold for score, _, _ in cases)
    return correct, routed_to_d


thresholds = [*scores, math.nextafter(scores[-1], math.inf)]
threshold = max(thresholds, key=lambda item: (measure(item)[0], -measure(item)[1], -item))
correct, routed_to_d = measure(threshold)
result = {
    "version": 1,
    "reader": "allenai/unifiedqa-v2-t5-3b-1363200",
    "config_sha256": config_sha256,
    "validation_pairs_sha256": hashlib.sha256(args.validation_pairs.read_bytes()).hexdigest(),
    "validation_rows": len(rows),
    "feature": "C.generated_mean_log_probability",
    "rule": "choose D if C score < threshold, else C",
    "objective": "maximize paired validation accuracy; prefer fewer D routes on a tie",
    "threshold": threshold,
    "validation_correct": {
        "C": sum(c for _, c, _ in cases),
        "D": sum(d for _, _, d in cases),
        "E": correct,
    },
    "validation_routed_to_d": routed_to_d,
}
if args.output.exists() and result != read_json(args.output):
    raise ValueError("Existing frozen router differs")
write_json(args.output, result)
print(
    f"Frozen E threshold {threshold:.12g}: {correct}/{len(rows)} correct, routes {routed_to_d} to D"
)
