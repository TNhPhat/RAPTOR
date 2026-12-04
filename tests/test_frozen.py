"""Checks the committed cohorts and manifest-only payload loading."""

import hashlib
import json
from pathlib import Path

import pytest

from raptor_bench.frozen import load_cohort
from raptor_bench.io import read_json


def test_committed_split_and_ids():
    manifest = read_json(Path(__file__).resolve().parents[1] / "data/manifest.json")
    assert manifest["seed"] == 42
    datasets = manifest["datasets"]
    validation = datasets["quality"]["cohorts"]["validation"]
    report = datasets["quality"]["cohorts"]["report"]
    assert (validation["official_split"], report["official_split"]) == ("train", "dev")
    validation_ids = {row["article_id"] for row in validation["articles"]}
    report_ids = {row["article_id"] for row in report["articles"]}
    assert len(validation_ids) == len(report_ids) == 18
    assert validation_ids.isdisjoint(report_ids)
    assert sum(len(row["question_ids"]) for row in validation["articles"]) == 309
    assert sum(len(row["question_ids"]) for row in report["articles"]) == 337
    for dataset in ("hotpotqa", "2wikimqa"):
        assert set(datasets[dataset]["cohorts"]) == {"report"}
        cohort = datasets[dataset]["cohorts"]["report"]
        assert cohort["official_split"] == "test"
        assert len({qid for row in cohort["articles"] for qid in row["question_ids"]}) == 200


def test_cohort_rejects_payload_or_id_drift(tmp_path):
    context = "First source paragraph. Second source paragraph."
    group = hashlib.sha256(context.encode()).hexdigest()
    row = {
        "_id": "official-id",
        "dataset": "hotpotqa",
        "context": context,
        "input": "What is the example?",
        "answers": ["A placeholder"],
    }
    blob = (json.dumps(row) + "\n").encode()
    payload = tmp_path / "hotpotqa-test.jsonl"
    payload.write_bytes(blob)
    path = tmp_path / "manifest.json"
    article = {"article_id": group, "question_ids": ["official-id"]}
    manifest = {
        "schema_version": 2,
        "datasets": {
            "hotpotqa": {
                "cohorts": {"report": {"official_split": "test", "articles": [article]}},
                "files": {
                    "test": {
                        "frozen": {
                            "path": payload.name,
                            "sha256": hashlib.sha256(blob).hexdigest(),
                            "bytes": len(blob),
                        }
                    }
                },
            }
        },
    }
    (example,) = load_cohort(path, manifest, "hotpotqa", "report")
    assert (example.id, example.group, example.sources[0].text) == ("official-id", group, context)
    with pytest.raises(ValueError, match="No frozen cohort"):
        load_cohort(path, manifest, "hotpotqa", "validation")
    article["question_ids"] = ["changed-id"]
    with pytest.raises(ValueError, match="IDs do not match"):
        load_cohort(path, manifest, "hotpotqa", "report")
    payload.write_bytes(blob + b"\n")
    with pytest.raises(ValueError, match="SHA-256"):
        load_cohort(path, manifest, "hotpotqa", "report")
