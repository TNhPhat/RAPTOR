"""Keep at most two merged D Kaggle notebooks active and collect completed output."""

import json
import time

from monitor_merged_skip import ACCOUNT, ROOT, action, status
from run_paper_kaggle_queue import account_environment

DATASETS = ("qasper", "narrativeqa", "hotpotqa", "2wikimqa")


def output_complete(dataset: str) -> bool:
    """Check that a local D JSONL has full, nonempty-context coverage."""
    run = ROOT / "runs/merged-skip-2026-12-07" / dataset
    receipt = run / "submission.json"
    if not receipt.exists():
        return False
    version = json.loads(receipt.read_text(encoding="utf-8"))["version"]
    output = run / f"v{version}"
    checks_path = output / "checks-d-skip.json"
    rows_path = output / "predictions-d-skip.jsonl"
    if not checks_path.exists() or not rows_path.exists():
        return False
    checks = json.loads(checks_path.read_text(encoding="utf-8"))
    if (
        checks["status"] != "complete"
        or checks["expected_questions"] != checks["written_questions"]
    ):
        return False
    rows = [json.loads(line) for line in rows_path.read_text(encoding="utf-8").splitlines()]
    return (
        len(rows) == checks["expected_questions"]
        and len({row["question_id"] for row in rows}) == len(rows)
        and all(row["condition"] == "D" and row["context_tokens"] > 0 for row in rows)
    )


def main() -> None:
    """Run queued datasets in order as Kaggle slots become available."""
    env = account_environment(ACCOUNT, "yayayhttps")
    finished = {dataset for dataset in DATASETS if output_complete(dataset)}
    last = {}
    while len(finished) != len(DATASETS):
        active = 0
        for dataset in DATASETS:
            if dataset in finished:
                continue
            run = ROOT / "runs/merged-skip-2026-12-07" / dataset
            if not (run / "submission.json").exists():
                continue
            state = status(dataset, env)
            if last.get(dataset) != state:
                print(f"{dataset}: {state}", flush=True)
                last[dataset] = state
            if state in ("RUNNING", "QUEUED", "PENDING"):
                active += 1
            elif state == "COMPLETE":
                if not output_complete(dataset):
                    action(dataset, "collect", env)
                if not output_complete(dataset):
                    raise RuntimeError(f"Incomplete collected output for {dataset}")
                finished.add(dataset)
                print(f"{dataset}: complete JSONL verified", flush=True)
            elif state in ("ERROR", "FAILED", "CANCELLED", "CANCELED"):
                raise RuntimeError(f"{dataset}: Kaggle worker {state}")
            else:
                active += 1
        for dataset in DATASETS:
            if active >= 2:
                break
            if dataset in finished:
                continue
            run = ROOT / "runs/merged-skip-2026-12-07" / dataset
            if not (run / "submission.json").exists():
                action(dataset, "submit", env)
                active += 1
        if len(finished) != len(DATASETS):
            time.sleep(60)
    print("All four D outputs collected and checked", flush=True)


if __name__ == "__main__":
    main()
