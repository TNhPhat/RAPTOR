"""Score a patched D reader against its unchanged D-skip answers on identical questions."""

import argparse
import hashlib
import importlib.util
import json
import os
import sys
from collections import defaultdict
from pathlib import Path


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rows(path):
    result = {}
    with path.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            row = json.loads(line)
            qid = row["question_id"]
            if qid in result:
                raise ValueError(f"Duplicate question on line {number}: {qid}")
            result[qid] = row
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument(
        "--dataset", choices=("qasper", "narrativeqa", "hotpotqa", "2wikimqa"), required=True
    )
    parser.add_argument("--source", default="gpu", choices=("gpu", "cpu", "interactive"))
    parser.add_argument("--original-predictions", type=Path)
    parser.add_argument("--resummary-run", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    repo = args.repo.resolve()
    os.environ["NLTK_DATA"] = str(repo / ".cache/nltk_data")
    sys.path.insert(0, str(repo / "scripts"))
    original_path = args.original_predictions or (
        repo / "runs/merged-skip-2026-12-07" / args.dataset / "v1/predictions-d-skip.jsonl"
    )
    run = args.resummary_run or repo / "runs/resummarized-top1-2026-12-07" / args.dataset
    if args.source in {"cpu", "interactive"}:
        folder = "cpu-v1" if args.source == "cpu" else "interactive-v1"
        patched_path = run / folder / "predictions-d-resummary.jsonl"
        checks = json.loads((run / folder / "checks-d-resummary.json").read_text(encoding="utf-8"))
        expected_device = "cpu" if args.source == "cpu" else "cuda:0"
        if checks["status"] != "complete" or checks["reader_device"] != expected_device:
            raise ValueError("Reader did not complete on the expected device")
        receipt = None
    else:
        receipt = json.loads((run / "receipt.json").read_text(encoding="utf-8"))
        patched_path = run / f"v{receipt['version']}" / "predictions-d-resummary.jsonl"
    original, patched = rows(original_path), rows(patched_path)
    patches = json.loads((run / "patches.json").read_text(encoding="utf-8"))
    affected = {qid for item in patches["patches"] for qid in item["affected_question_ids"]}
    if set(patched) != affected or not affected <= set(original):
        raise ValueError("Patched reader IDs differ from frozen affected cohort")
    if receipt is not None and digest(patched_path) != receipt["predictions_sha256"]:
        raise ValueError("Patched reader log hash differs from collection receipt")
    if args.source in {"cpu", "interactive"} and (
        checks["dataset"] != args.dataset
        or checks["expected_questions"] != len(affected)
        or checks["written_questions"] != len(patched)
        or checks["patch_sha256"] != digest(run / "patches.json")
    ):
        raise ValueError("CPU reader checks differ from frozen affected cohort")
    for qid, row in patched.items():
        old = original[qid]
        if (
            row["article_id"] != old["article_id"]
            or row["config_sha256"] != old["config_sha256"]
            or row["merged_export_sha256"] != old["merged_export_sha256"]
            or row["reader"] != old["reader"]
            or row["reader_revision"] != old["reader_revision"]
            or row["patch_sha256"] != digest(run / "patches.json")
            or row["reader_device"] != ("cpu" if args.source == "cpu" else "cuda:0")
            or row["dtype"] != "float32"
            or row["input_tokens"] > 512
            or row["selected_nodes"][0]["id"] != row["patch_node_id"]
        ):
            raise ValueError(f"Patched answer differs from frozen reader contract: {qid}")
    metric_rows = {}
    if args.dataset == "qasper":
        spec = importlib.util.spec_from_file_location(
            "score_paper", repo / "scripts/score_paper.py"
        )
        scorer = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(scorer)
        manifest = json.loads(
            (repo / "data/paper_benchmarks_manifest.json").read_text(encoding="utf-8")
        )
        entry = manifest["datasets"]["qasper"]
        evaluator, gold, evaluator_hash = scorer.qasper_gold(
            repo, entry, entry["selection"]["report"]
        )

        def evaluate(mapping, ids):
            predicted = {
                qid: {"answer": mapping[qid]["generated_text"], "evidence": []} for qid in ids
            }
            return evaluator.evaluate({qid: gold[qid] for qid in ids}, predicted)["Answer F1"] * 100

        metric_rows["Answer F1"] = {
            "D_skip_all": evaluate(original, original),
            "D_resummary_all": evaluate({**original, **patched}, original),
            "D_skip_affected": evaluate(original, affected),
            "D_resummary_affected": evaluate(patched, affected),
        }
        scorer_name = "official QASPER v0.3 Answer F1"
        scorer_hash = evaluator_hash
    elif args.dataset == "narrativeqa":
        spec = importlib.util.spec_from_file_location(
            "score_paper", repo / "scripts/score_paper.py"
        )
        scorer = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(scorer)
        manifest = json.loads(
            (repo / "data/paper_benchmarks_manifest.json").read_text(encoding="utf-8")
        )
        entry = manifest["datasets"]["narrativeqa"]
        gold = scorer.narrative_gold(repo, entry, entry["selection"]["report"])
        values = defaultdict(lambda: defaultdict(float))
        for qid, old in original.items():
            old_score = scorer.narrative_metrics(old["generated_text"], gold[qid])
            new_score = scorer.narrative_metrics(patched.get(qid, old)["generated_text"], gold[qid])
            for metric in ("rouge_l", "bleu_1", "bleu_4", "meteor"):
                values[metric]["D_skip_all"] += old_score[metric]
                values[metric]["D_resummary_all"] += new_score[metric]
                if qid in affected:
                    values[metric]["D_skip_affected"] += old_score[metric]
                    values[metric]["D_resummary_affected"] += new_score[metric]
        for metric, totals in values.items():
            metric_rows[metric] = {
                name: 100 * value / (len(affected) if name.endswith("affected") else len(original))
                for name, value in totals.items()
            }
        scorer_name = "adapted AllenNLP NarrativeQA metrics, best of two references"
        scorer_hash = digest(repo / "scripts/score_paper.py")
    else:
        from score_router import qa_f1

        gold = {
            item["_id"]: item["answers"]
            for item in (
                json.loads(line)
                for line in (repo / f"data/{args.dataset}-test.jsonl").open(encoding="utf-8")
            )
        }
        if set(original) != set(gold):
            raise ValueError("LongBench question IDs differ from frozen test file")

        def evaluate(mapping, ids):
            return (
                100
                * sum(qa_f1(mapping[qid]["generated_text"], gold[qid]) for qid in ids)
                / len(ids)
            )

        metric_rows["token_f1"] = {
            "D_skip_all": evaluate(original, original),
            "D_resummary_all": evaluate({**original, **patched}, original),
            "D_skip_affected": evaluate(original, affected),
            "D_resummary_affected": evaluate(patched, affected),
        }
        scorer_name = "LongBench token F1 via score_router.qa_f1"
        scorer_hash = digest(repo / "scripts/score_router.py")
    result = {
        "dataset": args.dataset,
        "questions_all": len(original),
        "questions_affected": len(affected),
        "scope": "paired D-skip vs reader-facing resummary; embeddings and ranks fixed",
        "reader_device": "cpu" if args.source == "cpu" else "cuda:0",
        "result_source": args.source,
        "scorer": scorer_name,
        "scorer_sha256": scorer_hash,
        "original_predictions_sha256": digest(original_path),
        "patched_predictions_sha256": digest(patched_path),
        "patch_sha256": digest(run / "patches.json"),
        "scores_percent": metric_rows,
    }
    out = args.out or run / f"score-resummary-{args.source}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
