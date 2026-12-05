"""Check that failed paper batches are logged and retried after other work."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts import run_paper_kaggle_queue, run_paper_trees


def test_tree_batch_failure_is_deferred_until_other_batches_finish(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    out = tmp_path / "runs"
    (repo / "data").mkdir(parents=True)
    (repo / "data/paper_benchmarks_manifest.json").write_text(
        json.dumps(
            {
                "datasets": {
                    "narrativeqa": {
                        "selection": {
                            "report": {"articles": [{"article_id": "a"}, {"article_id": "b"}]}
                        }
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    calls = []

    def fake_build(command, **_):
        number = int(command[command.index("--batch") + 1])
        calls.append(number)
        if number == 1 and calls.count(1) == 1:
            return SimpleNamespace(returncode=1)
        export = out / f"batch-{number}/local/kaggle-input/test_export.json"
        export.parent.mkdir(parents=True, exist_ok=True)
        export.write_text(json.dumps({"documents": [{"id": "ab"[number - 1]}]}), encoding="utf-8")
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(run_paper_trees.subprocess, "run", fake_build)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_paper_trees.py",
            "--repo",
            str(repo),
            "--out",
            str(out),
            "--dataset",
            "narrativeqa",
            "--role",
            "report",
            "--batch-size",
            "1",
        ],
    )
    run_paper_trees.main()
    assert calls == [1, 2, 1]
    events = [
        json.loads(line) for line in (out / "tree-batch-events.jsonl").read_text().splitlines()
    ]
    assert [(row["batch"], row["status"]) for row in events] == [
        (1, "deferred"),
        (2, "complete"),
        (1, "recovered"),
    ]


def test_reader_skips_unresolved_tree_and_retries_after_ready_batches(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    runs = tmp_path / "runs"
    (repo / "data").mkdir(parents=True)
    (repo / "data/paper_benchmarks_manifest.json").write_text(
        json.dumps(
            {
                "datasets": {
                    "narrativeqa": {
                        "selection": {
                            "report": {"articles": [{"article_id": str(i)} for i in range(4)]}
                        }
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    runs.mkdir()
    for number in (1, 3, 4):
        export = runs / f"batch-{number}/local/kaggle-input/test_export.json"
        export.parent.mkdir(parents=True)
        export.write_text("{}", encoding="utf-8")
    marker = runs / "batch-2/tree-unresolved.json"
    marker.parent.mkdir(parents=True)
    marker.write_text("{}", encoding="utf-8")
    account = tmp_path / "kaggle.json"
    account.write_text(json.dumps({"username": "alice", "key": "x" * 32}), encoding="utf-8")
    calls = []

    def fake_launch(command, **_):
        number = int(Path(command[-1]).name.split("-")[1])
        calls.append(number)
        return SimpleNamespace(returncode=int(number == 1 and calls.count(1) == 1))

    monkeypatch.setattr(run_paper_kaggle_queue.subprocess, "run", fake_launch)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_paper_kaggle_queue.py",
            "--repo",
            str(repo),
            "--runs",
            str(runs),
            "--account-file",
            str(account),
            "--owner",
            "alice",
            "--dataset",
            "narrativeqa",
            "--role",
            "report",
            "--batch-size",
            "1",
        ],
    )
    with pytest.raises(RuntimeError, match="Unresolved tree batches \\[2\\]"):
        run_paper_kaggle_queue.main()
    assert calls == [1, 3, 4, 1]
    events = [
        json.loads(line)
        for line in (runs / "reader-batch-events-alice.jsonl").read_text().splitlines()
    ]
    assert [(row["batch"], row["status"]) for row in events] == [
        (2, "tree_unresolved"),
        (1, "deferred"),
        (3, "complete"),
        (4, "complete"),
        (1, "recovered"),
    ]
