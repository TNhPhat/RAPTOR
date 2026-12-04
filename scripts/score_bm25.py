"""Score saved LongBench BM25/UnifiedQA answers against the frozen report split."""

import argparse
import hashlib
import json
import statistics
from pathlib import Path

from raptor_bench.frozen import load_cohort
from raptor_bench.io import read_json
from raptor_bench.scoring import answer_f1, normalize


def sha(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    repo = args.repo.resolve()
    manifest_path = repo / "data/manifest.json"
    manifest = read_json(manifest_path)
    config_hash = sha(repo / "config/final.yaml")
    results = {}
    for task in ("hotpotqa", "2wikimqa"):
        gold = {
            (example.group, example.id): example
            for example in load_cohort(manifest_path, manifest, task, "report")
        }
        saved = {}
        batches = []
        for batch in range(1, 5):
            job = args.runs / task / f"batch-{batch}"
            checkpoint = job / "predictions.jsonl"
            export_path = (
                repo
                / "runs/longbench-frozen-2026-11-28"
                / task
                / f"batch-{batch}/local/kaggle-input/test_export.json"
            )
            if not checkpoint.exists():
                raise ValueError(f"Missing BM25 checkpoint: {checkpoint}")
            export = read_json(export_path)
            if export["config_sha256"] != config_hash or export["dataset"] != task:
                raise ValueError(f"Changed frozen export: {export_path}")
            rows = [
                json.loads(line) for line in checkpoint.read_text(encoding="utf-8").splitlines()
            ]
            if len(rows) != 50:
                raise ValueError(f"Incomplete BM25 batch: {checkpoint}")
            for row in rows:
                key = (row["article_id"], row["question_id"])
                if (
                    key not in gold
                    or key in saved
                    or row["dataset"] != task
                    or row["cohort"] != f"{task}/report"
                    or row["condition"] != "B"
                    or row["batch"] != batch
                    or row["config_sha256"] != config_hash
                    or row["dtype"] != "float32"
                ):
                    raise ValueError(f"Invalid BM25 prediction: {key}")
                saved[key] = row
            batches.append({"batch": batch, "sha256": sha(checkpoint), "questions": len(rows)})
        if set(saved) != set(gold):
            raise ValueError(f"Incomplete frozen BM25 {task} report cohort")
        per_question = []
        for key, row in saved.items():
            answer = row["generated_text"]
            aliases = gold[key].answers
            value = max(
                (answer_f1(answer, alias) if normalize(answer) and normalize(alias) else 0.0)
                for alias in aliases
            )
            per_question.append((value, row["reader_seconds"]))
        results[task] = {
            "questions": len(per_question),
            "answer_f1": statistics.mean(score for score, _ in per_question),
            "reader_seconds_total": sum(seconds for _, seconds in per_question),
            "reader_seconds_mean": statistics.mean(seconds for _, seconds in per_question),
            "batches": batches,
        }
    output = {
        "metric": "LongBench answer token F1",
        "manifest_sha256": sha(manifest_path),
        "config_sha256": config_hash,
        "results": results,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
