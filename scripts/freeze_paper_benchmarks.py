"""Freeze source hashes and exact QASPER/NarrativeQA evaluation IDs.

This script reads source archives but never writes source text or answers to Git.
It produces a manifest for future dataset adapters; it does not run evaluation.
"""

import argparse
import csv
import hashlib
import io
import json
import random
import tarfile
from collections import defaultdict
from pathlib import Path

SEED = 42
PILOT_DOCUMENTS = 3
NARRATIVE_REVISION = "904246f6d1fe99a99a08a03501fe3e619af2cee5"
QASPER_TRAIN_DEV = "qasper-train-dev-v0.3.tgz"
QASPER_TEST = "qasper-test-and-evaluator-v0.3.tgz"
NARRATIVE_STORIES = "narrativeqa-stories-nyu-2017-12-20.tgz"
NARRATIVE_DOCUMENTS = "narrativeqa-documents.csv"
NARRATIVE_QAPS = "narrativeqa-qaps.csv"


def digest(blob: bytes) -> dict:
    """Return byte size and SHA-256 for a frozen source payload."""
    return {"bytes": len(blob), "sha256": hashlib.sha256(blob).hexdigest()}


def file_digest(path: Path) -> dict:
    """Hash a source file without loading it into memory."""
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            hasher.update(block)
    return {"bytes": path.stat().st_size, "sha256": hasher.hexdigest()}


def select_pilot(mapping: dict[str, list[str]]) -> list[str]:
    """Select three validation documents without consulting answers or scores."""
    return sorted(random.Random(SEED).sample(sorted(mapping), PILOT_DOCUMENTS))


def articles(mapping: dict[str, list[str]], ids: list[str]) -> list[dict]:
    """List all question IDs under each selected document ID."""
    return [
        {"article_id": article, "question_ids": sorted(mapping[article])} for article in sorted(ids)
    ]


def qasper(root: Path) -> dict:
    """Inventory official QASPER v0.3 splits and test evaluator."""
    locations = {
        "train": QASPER_TRAIN_DEV,
        "dev": QASPER_TRAIN_DEV,
        "test": QASPER_TEST,
    }
    mapping = {}
    files = {}
    evaluator = None
    for archive_name in (QASPER_TRAIN_DEV, QASPER_TEST):
        with tarfile.open(root / archive_name, "r:gz") as archive:
            for split, location in locations.items():
                if location != archive_name:
                    continue
                member = f"qasper-{split}-v0.3.json"
                blob = archive.extractfile(member).read()
                records = json.loads(blob)
                questions = {
                    article: [str(q["question_id"]) for q in record["qas"]]
                    for article, record in records.items()
                }
                if any(not ids or len(ids) != len(set(ids)) for ids in questions.values()):
                    raise ValueError(f"Missing or duplicate QASPER question in {split}")
                all_question_ids = [question for ids in questions.values() for question in ids]
                if len(all_question_ids) != len(set(all_question_ids)):
                    raise ValueError(f"Duplicate QASPER question ID across papers in {split}")
                if any(not record["full_text"] for record in records.values() if split != "train"):
                    raise ValueError(f"Missing QASPER full text in {split}")
                mapping[split] = questions
                files[split] = {
                    "archive": archive_name,
                    "member": member,
                    **digest(blob),
                    "documents": len(questions),
                    "questions": sum(map(len, questions.values())),
                }
            if archive_name == QASPER_TEST:
                evaluator = {
                    "archive": archive_name,
                    "member": "qasper_evaluator.py",
                    **digest(archive.extractfile("qasper_evaluator.py").read()),
                }
    for left, right in (("train", "dev"), ("train", "test"), ("dev", "test")):
        if set(mapping[left]) & set(mapping[right]):
            raise ValueError(f"QASPER document leakage: {left}/{right}")
    pilot = select_pilot(mapping["dev"])
    return {
        "version": "0.3",
        "builder_version": "0.3.0",
        "source": "AllenAI official S3 release",
        "archives": {
            name: {
                "url": f"https://qasper-dataset.s3.us-west-2.amazonaws.com/{name}",
                **file_digest(root / name),
            }
            for name in (QASPER_TRAIN_DEV, QASPER_TEST)
        },
        "files": files,
        "evaluator": evaluator,
        "selection": {
            "pilot": {"official_split": "dev", "articles": articles(mapping["dev"], pilot)},
            "report": {
                "official_split": "test",
                "articles": articles(mapping["test"], list(mapping["test"])),
            },
        },
        "known_source_issue": (
            "Train paper 1801.07804 has no full_text; it is outside pilot and report."
        ),
    }


def narrativeqa(root: Path) -> dict:
    """Pair pinned official QA metadata with the dated full-story snapshot."""
    documents_blob = (root / NARRATIVE_DOCUMENTS).read_bytes()
    qaps_blob = (root / NARRATIVE_QAPS).read_bytes()
    docs = list(csv.DictReader(io.StringIO(documents_blob.decode("utf-8"), newline="")))
    qaps = list(csv.DictReader(io.StringIO(qaps_blob.decode("utf-8"), newline="")))
    doc_map = {doc["document_id"]: doc for doc in docs}
    if len(doc_map) != len(docs):
        raise ValueError("Duplicate NarrativeQA document_id")
    question_map = defaultdict(list)
    for row_number, qa in enumerate(qaps, start=2):
        document_id = qa["document_id"]
        if document_id not in doc_map or qa["set"] != doc_map[document_id]["set"]:
            raise ValueError(f"NarrativeQA QA split mismatch at CSV row {row_number}")
        if not qa["question"] or not qa["answer1"] or not qa["answer2"]:
            raise ValueError(f"Incomplete NarrativeQA QA at CSV row {row_number}")
        question_map[document_id].append(f"{document_id}:qaps-row-{row_number}")
    if set(doc_map) != set(question_map):
        raise ValueError("A NarrativeQA document has no questions")
    stories = {}
    with tarfile.open(root / NARRATIVE_STORIES, "r:gz") as archive:
        for member in archive:
            if not member.isfile() or not member.name.endswith(".content"):
                continue
            document_id = Path(member.name).stem
            if document_id in stories:
                raise ValueError(f"Duplicate story {document_id}")
            blob = archive.extractfile(member).read()
            if not blob:
                raise ValueError(f"Empty story {document_id}")
            stories[document_id] = {"member": member.name, **digest(blob)}
    if set(stories) != set(doc_map):
        raise ValueError("NarrativeQA full-story coverage does not match metadata")
    splits = {
        split: {
            article: question_map[article]
            for article, doc in doc_map.items()
            if doc["set"] == split
        }
        for split in ("train", "valid", "test")
    }
    if sum(map(len, splits.values())) != len(doc_map):
        raise ValueError("Unexpected NarrativeQA split")
    pilot = select_pilot(splits["valid"])
    selected = set(pilot) | set(splits["test"])
    large_differences = [
        {
            "article_id": article,
            "official_split": doc_map[article]["set"],
            "metadata_bytes": int(doc_map[article]["story_file_size"]),
            "snapshot_bytes": stories[article]["bytes"],
        }
        for article in sorted(doc_map)
        if int(doc_map[article]["story_file_size"]) > 0
        and abs(stories[article]["bytes"] / int(doc_map[article]["story_file_size"]) - 1) > 0.1
    ]
    return {
        "task": "NarrativeQA-Story",
        "metadata_revision": NARRATIVE_REVISION,
        "metadata_source": "https://github.com/google-deepmind/narrativeqa",
        "metadata_files": {
            NARRATIVE_DOCUMENTS: digest(documents_blob),
            NARRATIVE_QAPS: digest(qaps_blob),
        },
        "full_stories": {
            "snapshot_date": "2017-12-20",
            "source": "https://cs.nyu.edu/~kcho/NarrativeQA/",
            "drive_file_id": "19ol41J8Obu-0bp5eOcaDqtt-dR_syrU-",
            "archive": NARRATIVE_STORIES,
            **file_digest(root / NARRATIVE_STORIES),
            "coverage_documents": len(stories),
            "large_size_differences": large_differences,
            "selected_story_files": {article: stories[article] for article in sorted(selected)},
        },
        "splits": {
            split: {"documents": len(mapping), "questions": sum(map(len, mapping.values()))}
            for split, mapping in splits.items()
        },
        "question_id_rule": "{document_id}:qaps-row-{one_based_CSV_row_number}",
        "selection": {
            "pilot": {"official_split": "valid", "articles": articles(splits["valid"], pilot)},
            "report": {
                "official_split": "test",
                "articles": articles(splits["test"], list(splits["test"])),
            },
        },
    }


def main() -> None:
    """Write an immutable-input inventory to a new output path."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    repo = args.repo.resolve()
    root = repo / "data" / "upstream"
    manifest = {
        "schema_version": 1,
        "selection_seed": SEED,
        "pilot_documents_per_dataset": PILOT_DOCUMENTS,
        "selection_policy": (
            "Three sorted dev/valid IDs sampled with Random(42); "
            "all questions per selected document. Full official test split for report."
        ),
        "tree_seeds_planned": [42],
        "benchmark_config": {
            "path": "config/final.yaml",
            **file_digest(repo / "config/final.yaml"),
        },
        "existing_manifest": {
            "path": "data/manifest.json",
            **file_digest(repo / "data/manifest.json"),
        },
        "datasets": {"qasper": qasper(root), "narrativeqa": narrativeqa(root)},
    }
    output = args.out.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(manifest, ensure_ascii=False, indent=2) + "\n"
    if output.exists() and output.read_text(encoding="utf-8") != data:
        raise ValueError(f"Refusing to replace changed manifest: {output}")
    output.write_text(data, encoding="utf-8")
    for name, value in manifest["datasets"].items():
        print(
            name,
            {
                role: (
                    len(selection["articles"]),
                    sum(len(x["question_ids"]) for x in selection["articles"]),
                )
                for role, selection in value["selection"].items()
            },
        )
    print(output, file_digest(output))


if __name__ == "__main__":
    main()
