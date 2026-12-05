"""Publish and checkpoint manifest-frozen paper batches on one Kaggle account."""

import argparse
import json
import math
import os
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path


def account_environment(path: Path, owner: str) -> dict[str, str]:
    """Load one user-supplied Kaggle credential without writing it to logs."""
    value = json.loads(path.read_text(encoding="utf-8"))
    if value.get("username") != owner or not isinstance(value.get("key"), str):
        raise ValueError("Kaggle credential owner or key format differs")
    env = os.environ.copy()
    env.pop("KAGGLE_USERNAME", None)
    env.pop("KAGGLE_KEY", None)
    env.pop("KAGGLE_API_TOKEN", None)
    if value["key"].startswith("KGAT_"):
        env["KAGGLE_API_TOKEN"] = value["key"]
    elif len(value["key"]) == 32:
        env["KAGGLE_USERNAME"] = owner
        env["KAGGLE_KEY"] = value["key"]
    else:
        raise ValueError("Unsupported Kaggle credential format")
    env["RAPTOR_KAGGLE_OWNER"] = owner
    env["PYTHONIOENCODING"] = "utf-8"
    return env


def scheduled_batches(start: int, last: int, stride: int) -> range:
    """Return one account's disjoint batch sequence within the frozen cohort."""
    if start < 1 or last < start or stride < 1:
        raise ValueError("Invalid scheduled batch range or stride")
    return range(start, last + 1, stride)


def record_batch_event(path: Path, batch: int, attempt: int, status: str, code: int) -> None:
    """Append a credential-free reader outcome for one assigned batch."""
    event = {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "batch": batch,
        "attempt": attempt,
        "status": status,
        "exit_code": code,
    }
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(event) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--account-file", type=Path, required=True)
    parser.add_argument("--owner", required=True)
    parser.add_argument("--dataset", choices=("qasper", "narrativeqa"), required=True)
    parser.add_argument("--role", choices=("pilot", "report"), required=True)
    parser.add_argument("--batch-size", type=int, required=True)
    parser.add_argument("--start-batch", type=int, default=1)
    parser.add_argument("--stop-batch", type=int)
    parser.add_argument("--stride", type=int, default=1)
    args = parser.parse_args()
    if min(args.batch_size, args.start_batch, args.stride) < 1:
        parser.error("batch-size, start-batch, and stride must be positive")
    repo, runs = args.repo.resolve(), args.runs.resolve()
    frozen = json.loads((repo / "data/paper_benchmarks_manifest.json").read_text(encoding="utf-8"))
    selection = frozen["datasets"][args.dataset]["selection"][args.role]["articles"]
    total = math.ceil(len(selection) / args.batch_size)
    last = args.stop_batch or total
    if not 1 <= args.start_batch <= last <= total:
        parser.error(f"batch range must be within 1..{total}")
    env = account_environment(args.account_file.resolve(), args.owner)
    event_path = runs / f"reader-batch-events-{args.owner}.jsonl"
    pending = set(scheduled_batches(args.start_batch, last, args.stride))
    deferred = []
    missing_trees = []

    def launch(number: int) -> int:
        job = runs / f"batch-{number}"
        result = subprocess.run(
            [
                sys.executable,
                str(repo / "scripts/launch_paper.py"),
                "--repo",
                str(repo),
                "--job",
                str(job),
            ],
            cwd=repo,
            env=env,
            check=False,
        )
        return result.returncode

    while pending:
        ready = []
        for number in sorted(pending):
            job = runs / f"batch-{number}"
            if (job / "local/kaggle-input/test_export.json").exists():
                ready.append(number)
            elif (job / "tree-unresolved.json").exists():
                pending.remove(number)
                missing_trees.append(number)
                record_batch_event(event_path, number, 0, "tree_unresolved", 1)
                print(
                    f"{args.dataset}/{args.role} batch {number}/{total}: tree unresolved",
                    flush=True,
                )
        if not ready:
            if pending:
                print(
                    f"{args.dataset}/{args.role}: awaiting tree exports for "
                    f"{len(pending)} assigned batches",
                    flush=True,
                )
                time.sleep(60)
            continue
        for number in ready:
            pending.remove(number)
            code = launch(number)
            if code:
                deferred.append(number)
                record_batch_event(event_path, number, 1, "deferred", code)
                print(
                    f"{args.dataset}/{args.role} batch {number}/{total}: reader failed; "
                    "deferred until final pass",
                    flush=True,
                )
                continue
            record_batch_event(event_path, number, 1, "complete", 0)
            print(f"{args.dataset}/{args.role} batch {number}/{total}: answers saved", flush=True)

    unresolved = []
    for number in deferred:
        for attempt in (2, 3):
            print(f"{args.dataset}/{args.role} batch {number}/{total}: retrying", flush=True)
            code = launch(number)
            if code == 0:
                record_batch_event(event_path, number, attempt, "recovered", 0)
                print(f"{args.dataset}/{args.role} batch {number}/{total}: recovered", flush=True)
                break
            record_batch_event(event_path, number, attempt, "retry_failed", code)
            if attempt == 2:
                time.sleep(60)
        else:
            unresolved.append(number)
            record_batch_event(event_path, number, 3, "unresolved", code)
    if missing_trees or unresolved:
        raise RuntimeError(
            f"Unresolved tree batches {missing_trees}; unresolved reader batches {unresolved}"
        )


if __name__ == "__main__":
    main()
