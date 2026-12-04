"""Publish and checkpoint manifest-frozen paper batches on one Kaggle account."""

import argparse
import json
import math
import os
import subprocess
import sys
import time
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
    for number in scheduled_batches(args.start_batch, last, args.stride):
        job = runs / f"batch-{number}"
        export_path = job / "local/kaggle-input/test_export.json"
        while not export_path.exists():
            print(
                f"{args.dataset}/{args.role} batch {number}/{total}: awaiting tree export",
                flush=True,
            )
            time.sleep(60)
        failures = 0
        while True:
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
            if result.returncode == 0:
                print(
                    f"{args.dataset}/{args.role} batch {number}/{total}: answers saved", flush=True
                )
                break
            failures += 1
            if failures >= 3:
                raise RuntimeError(
                    f"{args.dataset}/{args.role} batch {number} failed three times; "
                    f"inspect its private Kaggle receipt and output"
                )
            print(
                f"{args.dataset}/{args.role} batch {number}: launcher retry {failures}/2",
                flush=True,
            )
            time.sleep(60)


if __name__ == "__main__":
    main()
