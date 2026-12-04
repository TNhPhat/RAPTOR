"""Merge validated paper QA batch checkpoints without losing raw reader output."""

import argparse
import hashlib
import json
from pathlib import Path


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True, type=Path)
    parser.add_argument("--dataset", required=True, choices=("qasper", "narrativeqa"))
    parser.add_argument("--role", required=True, choices=("pilot", "report"))
    parser.add_argument("--runs", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    repo = args.repo.resolve()
    frozen = json.loads((repo / "data/paper_benchmarks_manifest.json").read_text(encoding="utf-8"))
    selection = frozen["datasets"][args.dataset]["selection"][args.role]
    expected = {
        qid: article["article_id"]
        for article in selection["articles"]
        for qid in article["question_ids"]
    }
    if len(expected) != sum(len(article["question_ids"]) for article in selection["articles"]):
        raise ValueError("Frozen cohort contains duplicate question IDs")
    found = {}
    batches = []
    config_hash = None
    for checkpoint in sorted(args.runs.glob("batch-*/predictions.jsonl")):
        batch_dir = checkpoint.parent
        export_path = batch_dir / "local/kaggle-input/test_export.json"
        publication_path = batch_dir / "publication.json"
        if not export_path.exists() or not publication_path.exists():
            raise ValueError(f"Missing batch provenance: {batch_dir}")
        export = json.loads(export_path.read_text(encoding="utf-8"))
        publication = json.loads(publication_path.read_text(encoding="utf-8"))
        if (
            export["dataset"] != args.dataset
            or export["cohort"] != f"{args.dataset}/{args.role}"
            or export["frozen_manifest_sha256"]
            != digest(repo / "data/paper_benchmarks_manifest.json")
            or publication["input_sha256"] != digest(export_path)
        ):
            raise ValueError(f"Changed batch provenance: {batch_dir}")
        if config_hash is None:
            config_hash = export["config_sha256"]
        elif export["config_sha256"] != config_hash:
            raise ValueError("Batches use different configurations")
        batch_questions = {
            q["id"]
            for item in export["documents"]
            for q in json.loads(
                (batch_dir / "local/kaggle-input" / f"{item['id']}-tree.json").read_text(
                    encoding="utf-8"
                )
            )["questions"]
        }
        rows = [json.loads(line) for line in checkpoint.read_text(encoding="utf-8").splitlines()]
        for row in rows:
            qid, condition = row["question_id"], row["condition"]
            key = (qid, condition)
            if (
                qid not in expected
                or qid not in batch_questions
                or row["article_id"] != expected[qid]
                or condition not in "CD"
                or row["config_sha256"] != config_hash
                or row["input_sha256"] != publication["input_sha256"]
                or key in found
            ):
                raise ValueError(f"Invalid or duplicate saved answer: {key}")
            found[key] = row
        batches.append(
            {
                "batch": export["batch"],
                "questions": len(batch_questions),
                "saved_rows": len(rows),
                "checkpoint_sha256": digest(checkpoint),
                "input_sha256": publication["input_sha256"],
            }
        )
    ordered = [found[key] for qid in expected for key in ((qid, "C"), (qid, "D")) if key in found]
    complete = len(ordered) == len(expected) * 2
    if complete and any((qid, condition) not in found for qid in expected for condition in "CD"):
        raise ValueError("Paired C/D coverage differs")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        "".join(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in ordered),
        encoding="utf-8",
    )
    status = {
        "dataset": args.dataset,
        "cohort": args.role,
        "expected_questions": len(expected),
        "saved_questions": sum((qid, "C") in found and (qid, "D") in found for qid in expected),
        "saved_rows": len(ordered),
        "complete": complete,
        "config_sha256": config_hash,
        "manifest_sha256": digest(repo / "data/paper_benchmarks_manifest.json"),
        "output_sha256": digest(args.out),
        "batches": batches,
    }
    status_path = args.out.with_suffix(".status.json")
    status_path.write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(status, indent=2))


if __name__ == "__main__":
    main()
