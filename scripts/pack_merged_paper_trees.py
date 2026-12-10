"""Package verified paper benchmark tree batches as one private Kaggle input."""

import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


def sha(path: Path) -> str:
    """Return the SHA-256 digest of a file's exact bytes."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main() -> None:
    """Verify all available report batches and write one merged tree archive."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument(
        "--dataset", choices=("qasper", "narrativeqa", "hotpotqa", "2wikimqa"), required=True
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    repo, output = args.repo.resolve(), args.output.resolve()
    paper = args.dataset in ("qasper", "narrativeqa")
    root = (
        repo / "runs/paper-bench-2026-12-03" / args.dataset / "report"
        if paper
        else repo / "runs/longbench-frozen-2026-11-28" / args.dataset
    )
    frozen_path = repo / ("data/paper_benchmarks_manifest.json" if paper else "data/manifest.json")
    frozen = json.loads(frozen_path.read_text(encoding="utf-8"))
    selection = (
        frozen["datasets"][args.dataset]["selection"]["report"]
        if paper
        else frozen["datasets"][args.dataset]["cohorts"]["report"]
    )
    expected = {item["article_id"]: set(item["question_ids"]) for item in selection["articles"]}
    batches = sorted(root.glob("batch-*/local/kaggle-input/test_export.json"))
    if not batches:
        raise ValueError(f"No exported tree batches for {args.dataset}")
    config_hash = None
    config_path = None
    documents = []
    files = {}
    source_batches = []
    observed = set()
    for path in batches:
        folder = path.parent
        export = json.loads(path.read_text(encoding="utf-8"))
        if (
            export["dataset"] != args.dataset
            or export["cohort"] != f"{args.dataset}/report"
            or export["frozen_manifest_sha256"] != sha(frozen_path)
            or export["tree_seed"] != 42
            or export["batch"] != int(path.parents[2].name.removeprefix("batch-"))
        ):
            raise ValueError(f"Changed batch provenance: {path}")
        if config_hash is None:
            config_hash = export["config_sha256"]
            config_path = folder / "final.yaml"
        elif export["config_sha256"] != config_hash:
            raise ValueError("Merged batches have different configurations")
        if sha(folder / "final.yaml") != config_hash:
            raise ValueError(f"Changed frozen config: {folder}")
        source_batches.append({"batch": export["batch"], "sha256": sha(path)})
        for item in export["documents"]:
            article = item["id"]
            if article in observed or article not in expected:
                raise ValueError(f"Duplicate or unknown article {article}")
            observed.add(article)
            tree_name = f"{article}-tree.json"
            tree_path = folder / tree_name
            if sha(tree_path) != item["sha256"]:
                raise ValueError(f"Changed tree {article}")
            tree = json.loads(tree_path.read_text(encoding="utf-8"))
            question_ids = {question["id"] for question in tree["questions"]}
            if (
                tree["id"] != article
                or len(question_ids) != len(tree["questions"])
                or question_ids != expected[article]
                or len(question_ids) != item["questions"]
            ):
                raise ValueError(f"Tree questions differ from frozen manifest: {article}")
            files[tree_name] = tree_path
            for name, digest in tree["files"].items():
                source = folder / name
                if name in files or sha(source) != digest:
                    raise ValueError(f"Duplicate or changed array: {name}")
                files[name] = source
            documents.append({**item, "source_batch": export["batch"]})
    assert config_path is not None and config_hash is not None
    documents.sort(key=lambda item: item["id"])
    merged = {
        "dataset": args.dataset,
        "cohort": f"{args.dataset}/report",
        "variant": "skip_oversized_nodes_top_100",
        "tree_seed": 42,
        "config_sha256": config_hash,
        "frozen_manifest_sha256": sha(frozen_path),
        "source_batches": source_batches,
        "documents": documents,
        "expected_articles": len(expected),
        "observed_articles": len(documents),
        "observed_questions": sum(item["questions"] for item in documents),
    }
    output.mkdir(parents=True, exist_ok=True)
    manifest_bytes = (json.dumps(merged, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    (output / "merged_export.json").write_bytes(manifest_bytes)
    archive = output / f"raptor-paper-{args.dataset}-merged-trees.zip"
    with ZipFile(archive, "w", ZIP_DEFLATED, compresslevel=3) as pack:
        pack.writestr("merged_export.json", manifest_bytes)
        pack.write(config_path, "final.yaml")
        for name, source in sorted(files.items()):
            pack.write(source, name)
    receipt = {
        "dataset": args.dataset,
        "archive": str(archive),
        "archive_sha256": sha(archive),
        "merged_export_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
        "config_sha256": config_hash,
        "batch_count": len(batches),
        "articles": len(documents),
        "questions": merged["observed_questions"],
        "files": len(files) + 2,
        "archive_bytes": archive.stat().st_size,
    }
    (output / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(receipt, indent=2), flush=True)


if __name__ == "__main__":
    main()
