"""Verify validation coverage and export one matched C/D record per question."""

import argparse
import hashlib
import json
import math
import subprocess
from collections import Counter
from pathlib import Path

import yaml

from raptor_bench.frozen import load_cohort
from raptor_bench.io import read_json, read_jsonl, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--local", type=Path, required=True)
    parser.add_argument("--kaggle", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    frozen_yaml = (args.repo / "config/final.yaml").read_bytes()
    tagged_yaml = subprocess.check_output(
        [
            "git",
            "-c",
            f"safe.directory={args.repo.as_posix()}",
            "-C",
            str(args.repo),
            "show",
            "v-frozen:config/final.yaml",
        ]
    )
    if tagged_yaml != frozen_yaml:
        raise ValueError("Working configuration differs from the version tagged v-frozen")
    config_sha256 = hashlib.sha256(frozen_yaml).hexdigest()
    config = yaml.safe_load(frozen_yaml)
    reader = config["reader"]
    dataset = config["dataset"]
    cohort = f"{dataset['name']}/{dataset['cohort']}"
    manifest_path = args.repo / dataset["manifest"]
    manifest_sha256 = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    if manifest_sha256 != dataset["manifest_sha256"]:
        raise ValueError("Dataset manifest differs from v-frozen")
    examples = load_cohort(
        manifest_path, read_json(manifest_path), dataset["name"], dataset["cohort"]
    )
    gold = {(example.group, example.id): example for example in examples}
    metrics = read_json(args.kaggle / "kaggle_metrics.json")
    if (
        metrics["config_sha256"] != config_sha256
        or metrics["dtype"] != reader["dtype"]
        or metrics["reader"] != reader
        or metrics["conditions"] != config["conditions"]
        or metrics["frozen_manifest_sha256"] != manifest_sha256
    ):
        raise ValueError("Kaggle metadata differs from v-frozen")

    predictions = {}
    counts = Counter()
    correct = Counter()
    hard_correct = Counter()
    rows = read_jsonl(args.kaggle / "predictions.jsonl")
    for row in rows:
        key = (row["article_id"], row["question_id"])
        condition = row["condition"]
        group = (*key, condition)
        if (
            key not in gold
            or condition not in config["conditions"]
            or group in predictions
            or row["cohort"] != cohort
            or row["config_sha256"] != config_sha256
            or row["retrieval"] != config["conditions"][condition]
        ):
            raise ValueError(f"Unexpected, mismatched or duplicate prediction {group}")
        if (
            not 1 <= row["input_tokens"] <= reader["input_tokens"]
            or not 0 <= row["context_tokens"] <= reader["context_tokens"]
            or row["mapped_option"] not in {"A", "B", "C", "D"}
            or not math.isfinite(row["generated_mean_log_probability"])
        ):
            raise ValueError(f"Prediction violates frozen reader checks {group}")
        traces = [*row["selected_nodes"], *row["top_retrieval"]]
        if (condition == "A" and (traces or row["context_tokens"])) or (
            condition in "BC" and any(node["layer"] for node in traces)
        ):
            raise ValueError(f"Unexpected retrieval layer in {group}")
        predictions[group] = row
        counts[condition] += 1
        hit = row["mapped_option"] == gold[key].answers[0]
        correct[condition] += hit
        hard_correct[condition] += hit and gold[key].hard
    expected = {
        (article, question, condition)
        for article, question in gold
        for condition in config["conditions"]
    }
    if predictions.keys() != expected or metrics["predictions"] != len(rows):
        raise ValueError("Incomplete validation prediction grid")

    index = read_json(args.local / "local_metrics.json")
    if index["config_sha256"] != config_sha256 or {d["id"] for d in index["documents"]} != {
        a for a, _ in gold
    }:
        raise ValueError("Local index differs from v-frozen validation scope")
    tree_stats = []
    for doc in index["documents"]:
        stats = doc["summary_checks"]
        if doc["config_sha256"] != config_sha256 or any(
            record["config_sha256"] != config_sha256
            or record["summary_tokens"] <= 0
            or record["finish_reason"] not in {"stop", "end_turn"}
            for record in stats
        ):
            raise ValueError(f"Invalid summary provenance or completeness for {doc['id']}")
        log = args.local / "summaries" / doc["id"] / "summary_api.jsonl"
        events = read_jsonl(log) if log.exists() else []
        if any(event["config_sha256"] != config_sha256 for event in events):
            raise ValueError(f"Provider log hash differs for {doc['id']}")
        costs = [event.get("usage", {}).get("cost") for event in events if event.get("usage")]
        tree_stats.append(
            {
                "article": doc["id"],
                "summaries": len(stats),
                "layers": doc["layers_including_leaves"],
                "rho": doc["mean_rho"],
                "build_seconds": doc["build_seconds"],
                "provider_attempts": len(events),
                "glm_reported_cost_usd": sum(x for x in costs if x is not None),
            }
        )

    args.out.mkdir(parents=True, exist_ok=True)
    pairs_path = args.out / "router_cd.jsonl"
    temporary = pairs_path.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as stream:
        for key, example in gold.items():
            pair = {
                "config_sha256": config_sha256,
                "cohort": cohort,
                "article_id": key[0],
                "question_id": key[1],
                "gold_option": example.answers[0],
                "hard": example.hard,
            }
            for condition in "CD":
                row = predictions[(*key, condition)]
                pair[condition] = {**row, "correct": row["mapped_option"] == example.answers[0]}
            stream.write(json.dumps(pair, ensure_ascii=False, allow_nan=False) + "\n")
    temporary.replace(pairs_path)

    summary = {
        "config_sha256": config_sha256,
        "tag": "v-frozen",
        "cohort": cohort,
        "articles": len(tree_stats),
        "questions": len(gold),
        "predictions": len(rows),
        "predictions_by_condition": dict(counts),
        "correct_by_condition": dict(correct),
        "hard_questions": sum(example.hard for example in examples),
        "hard_correct": dict(hard_correct),
        "maximum_input_tokens": max(row["input_tokens"] for row in rows),
        "option_likelihood_fallbacks": sum(row["option_scores"] is not None for row in rows),
        "router_pairs": len(gold),
        "tree": tree_stats,
        "kaggle": metrics,
    }
    write_json(args.out / "validation_checks.json", summary)
    print(f"Verified {len(rows)} predictions and wrote {len(gold)} C/D pairs with {config_sha256}")


if __name__ == "__main__":
    main()
