"""Monitor two paper reader runs, then submit and collect two LongBench runs."""

import json
import re
import subprocess
import sys
import time
from pathlib import Path

from run_paper_kaggle_queue import account_environment

ROOT = Path(__file__).resolve().parent.parent
ACCOUNT = Path(r"D:\kaggle account\phat_clc\kaggle.json")
FIRST = ("qasper", "narrativeqa")
SECOND = ("hotpotqa", "2wikimqa")


def run_command(*args: str, env: dict[str, str]) -> str:
    """Execute a Kaggle command without exposing account credentials."""
    result = subprocess.run(
        args,
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=1800,
        check=False,
    )
    output = (result.stdout + result.stderr).strip()
    if result.returncode:
        raise RuntimeError(f"{' '.join(args[:3])}: {output[-600:]}")
    return output


def action(dataset: str, name: str, env: dict[str, str]) -> None:
    """Run the credential-free submission or collection action for a dataset."""
    output = run_command(
        sys.executable,
        str(ROOT / "scripts/submit_merged_skip_kaggle.py"),
        name,
        "--repo",
        str(ROOT),
        "--dataset",
        dataset,
        "--account-file",
        str(ACCOUNT),
        env=env,
    )
    print(f"{dataset}: {output[-1000:]}", flush=True)


def status(dataset: str, env: dict[str, str]) -> str:
    """Return the current Kaggle worker state using the submitted notebook slug."""
    saved = json.loads(
        (ROOT / "runs/merged-skip-2026-12-07" / dataset / "submission.json").read_text(
            encoding="utf-8"
        )
    )
    output = run_command("kaggle", "--no-warn", "kernels", "status", saved["kernel"], env=env)
    match = re.search(r"KernelWorkerStatus\.([A-Z_]+)", output)
    if not match:
        raise RuntimeError(f"Cannot parse status for {dataset}: {output[-500:]}")
    return match[1]


def wait_pair(datasets: tuple[str, str], env: dict[str, str]) -> None:
    """Collect each completed notebook and stop on a failed worker."""
    collected = set()
    last = {}
    while len(collected) < len(datasets):
        for dataset in datasets:
            if dataset in collected:
                continue
            state = status(dataset, env)
            if last.get(dataset) != state:
                print(f"{dataset}: {state}", flush=True)
                last[dataset] = state
            if state in ("ERROR", "FAILED", "CANCELLED", "CANCELED"):
                action(dataset, "collect", env)
                raise RuntimeError(f"{dataset} notebook {state}")
            if state == "COMPLETE":
                action(dataset, "collect", env)
                collected.add(dataset)
        if len(collected) < len(datasets):
            time.sleep(60)


def main() -> None:
    """Run the two-dataset sequence with checked local output receipts."""
    env = account_environment(ACCOUNT, "yayayhttps")
    wait_pair(FIRST, env)
    print("First pair complete; submitting LongBench pair", flush=True)
    for dataset in SECOND:
        action(dataset, "submit", env)
    wait_pair(SECOND, env)
    print("All four merged D runs collected", flush=True)


if __name__ == "__main__":
    main()
