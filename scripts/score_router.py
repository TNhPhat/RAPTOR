"""Score fixed C/D routing and its label-aware upper bound on frozen report cohorts."""

import argparse
import hashlib
import json
import statistics
from pathlib import Path

from raptor_bench.frozen import load_cohort
from raptor_bench.io import read_json, read_jsonl, write_json
from raptor_bench.scoring import answer_f1, normalize


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def qa_f1(prediction, aliases):
    scores = [
        answer_f1(prediction, answer) if normalize(answer) and normalize(prediction) else 0.0
        for answer in aliases
    ]
    return max(scores)


def evaluate(repo, dataset, raw, router_path, output):
    manifest_path = repo / "data/manifest.json"
    router = read_json(router_path)
    router_sha = file_hash(router_path)
    config_sha = file_hash(repo / "config/final.yaml")
    if router["config_sha256"] != config_sha:
        raise ValueError("Router configuration checksum does not match the frozen YAML")
    gold = {
        (item.group, item.id): item
        for item in load_cohort(manifest_path, read_json(manifest_path), dataset, "report")
    }
    selected = {}
    for row in raw:
        if row["condition"] not in {"C", "D", "E"}:
            continue
        key = (row["tree_seed"], row["article_id"], row["question_id"], row["condition"])
        if (
            key in selected
            or row["cohort"] != f"{dataset}/report"
            or row["config_sha256"] != config_sha
            or row["router_sha256"] != router_sha
            or row["reader"] != router["reader"]
        ):
            raise ValueError(f"Incompatible or repeated prediction: {key}")
        selected[key] = row
    seeds = (42, 43, 44) if dataset == "quality" else (42,)
    if selected.keys() != {
        (seed, *key, condition) for seed in seeds for key in gold for condition in "CDE"
    }:
        raise ValueError(f"Incomplete C/D/E results for {dataset}")
    reports, decisions = {}, []
    field = "mapped_option" if dataset == "quality" else "generated_text"
    for seed in seeds:
        for key, example in gold.items():
            c, d, e = [selected[(seed, *key, condition)] for condition in "CDE"]
            confidence = c["generated_mean_log_probability"]
            routed = "D" if confidence < router["threshold"] else "C"
            if e["routed_from"] != routed or e[field] != (c if routed == "C" else d)[field]:
                raise ValueError("Saved E disagrees with the frozen threshold")
            if dataset == "quality":
                scores = {
                    code: float(row[field] == example.answers[0])
                    for code, row in zip("CDE", (c, d, e), strict=True)
                }
            else:
                scores = {
                    code: qa_f1(row[field], example.answers)
                    for code, row in zip("CDE", (c, d, e), strict=True)
                }
            oracle = "D" if scores["D"] > scores["C"] else "C"
            decisions.append(
                {
                    "seed": seed,
                    "article_id": key[0],
                    "question_id": key[1],
                    "hard": example.hard,
                    "C_prediction": c[field],
                    "D_prediction": d[field],
                    "E_prediction": e[field],
                    "C_confidence": confidence,
                    "router_chose": routed,
                    "oracle_chose": oracle,
                    "oracle_prediction": (c if oracle == "C" else d)[field],
                    "scores": {**scores, "oracle": scores[oracle]},
                    "config_sha256": config_sha,
                    "router_sha256": router_sha,
                }
            )
    for scope in ("overall", "HARD") if dataset == "quality" else ("overall",):
        rows = [row for row in decisions if scope == "overall" or row["hard"]]
        summaries = {}
        for condition in ("C", "D", "E", "oracle"):
            means = [
                statistics.mean(row["scores"][condition] for row in rows if row["seed"] == s)
                for s in seeds
            ]
            summaries[condition] = {
                "mean": statistics.mean(means),
                "by_seed": dict(zip(map(str, seeds), means, strict=True)),
                "seed_sd": statistics.stdev(means) if len(means) > 1 else None,
            }
        reports[scope] = {
            "questions_per_seed": len(rows) // len(seeds),
            "metrics": summaries,
            "E_D_routes": sum(row["router_chose"] == "D" for row in rows),
            "oracle_D_routes": sum(row["oracle_chose"] == "D" for row in rows),
        }
    output.mkdir(parents=True, exist_ok=True)
    with (output / "paired_router_decisions.jsonl").open(
        "w", encoding="utf-8", newline="\n"
    ) as stream:
        for row in decisions:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    result = {
        "dataset": dataset,
        "cohort": "report",
        "metric": "accuracy" if dataset == "quality" else "LongBench answer token F1",
        "config_sha256": config_sha,
        "router_sha256": router_sha,
        "manifest_sha256": file_hash(manifest_path),
        "threshold": router["threshold"],
        "seeds": list(seeds),
        "results": reports,
    }
    write_json(output / "router_results.json", result)
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--dataset", choices=("quality", "2wikimqa", "hotpotqa"), required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--router", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    evaluate(args.repo, args.dataset, read_jsonl(args.predictions), args.router, args.out)
