from __future__ import annotations

import json

import pytest

from scripts.score_paper import load_selection


def _entry() -> dict:
    return {
        "selection": {
            "report": {
                "official_split": "test",
                "articles": [
                    {"article_id": "article-a", "question_ids": ["q1", "q2"]},
                    {"article_id": "article-b", "question_ids": ["q3"]},
                ],
            }
        }
    }


def _cohort(path, selection: dict, manifest_sha256: str = "frozen-hash"):
    path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "datasets": {
                    "narrativeqa": {
                        "role": "report",
                        "scope": "evaluated_subset",
                        "source_manifest_sha256": manifest_sha256,
                        "selection": selection,
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    return path


def test_default_selection_stays_full_frozen_cohort():
    frozen = _entry()["selection"]["report"]
    selection, scope = load_selection(_entry(), "narrativeqa", "report", "frozen-hash", None)
    assert selection == frozen
    assert scope == "full_frozen_cohort"


def test_evaluated_subset_requires_exact_frozen_ids(tmp_path):
    selection = {
        "official_split": "test",
        "articles": [{"article_id": "article-a", "question_ids": ["q2"]}],
    }
    cohort_path = _cohort(tmp_path / "cohort.json", selection)
    actual, scope = load_selection(_entry(), "narrativeqa", "report", "frozen-hash", cohort_path)
    assert actual == selection
    assert scope == "evaluated_subset"


@pytest.mark.parametrize(
    "selection",
    [
        {
            "official_split": "test",
            "articles": [{"article_id": "article-x", "question_ids": ["q9"]}],
        },
        {
            "official_split": "test",
            "articles": [
                {"article_id": "article-a", "question_ids": ["q1"]},
                {"article_id": "article-a", "question_ids": ["q2"]},
            ],
        },
        {
            "official_split": "test",
            "articles": [{"article_id": "article-b", "question_ids": ["q1"]}],
        },
    ],
)
def test_evaluated_subset_rejects_unknown_duplicate_or_misassigned_ids(tmp_path, selection):
    cohort_path = _cohort(tmp_path / "cohort.json", selection)
    with pytest.raises(ValueError):
        load_selection(_entry(), "narrativeqa", "report", "frozen-hash", cohort_path)


def test_evaluated_subset_rejects_wrong_manifest_hash(tmp_path):
    cohort_path = _cohort(
        tmp_path / "cohort.json",
        {
            "official_split": "test",
            "articles": [{"article_id": "article-a", "question_ids": ["q1"]}],
        },
        manifest_sha256="different-hash",
    )
    with pytest.raises(ValueError, match="provenance"):
        load_selection(_entry(), "narrativeqa", "report", "frozen-hash", cohort_path)
