"""Launch and checkpoint eight BM25/UnifiedQA Kaggle batches."""

import argparse
import hashlib
import json
import os
import re
import subprocess
import time
from pathlib import Path

TASKS = ("hotpotqa", "2wikimqa")
BATCHES = range(1, 5)


def kaggle_owner() -> str:
    """Return the explicitly configured Kaggle owner for optional submissions."""
    owner = os.environ.get("RAPTOR_KAGGLE_OWNER", "").strip()
    if not owner:
        raise RuntimeError("Set RAPTOR_KAGGLE_OWNER before using Kaggle submission commands")
    if not re.fullmatch(r"[A-Za-z0-9_-]+", owner):
        raise ValueError("RAPTOR_KAGGLE_OWNER contains unsupported characters")
    return owner


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def kaggle(args, cwd=None, tolerate=False):
    result = subprocess.run(
        ["kaggle", "--no-warn", *args],
        cwd=cwd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=1200,
    )
    message = (result.stdout + result.stderr).strip()
    if result.returncode and not tolerate:
        raise RuntimeError(f"Kaggle {' '.join(args[:2])}: {message[-1000:]}")
    return result.returncode, message


def source(repo):
    path = repo / "scripts" / "kaggle_bm25_openqa.py"
    data = path.read_text(encoding="utf-8")
    if data.count("EXPORT_SHA256_PLACEHOLDER") != 1:
        raise ValueError("Unexpected kernel template")
    return data


def job_paths(repo, root, task, batch):
    old = repo / "runs" / "longbench-frozen-2026-11-28" / task / f"batch-{batch}"
    job = root / task / f"batch-{batch}"
    return old, job


def expected_ids(old):
    export = read(old / "local/kaggle-input/test_export.json")
    if len(export["documents"]) != 50:
        raise ValueError("Expected 50 LongBench questions per batch")
    ids = {}
    for item in export["documents"]:
        article = item["id"]
        tree = old / "local/kaggle-input" / f"{article}-tree.json"
        if sha(tree) != item["sha256"]:
            raise ValueError(f"Changed tree for {article}")
        question = read(tree)["questions"]
        if len(question) != 1:
            raise ValueError(f"Wrong question count for {article}")
        ids[article] = question[0]["id"]
    return export, ids


def validate_rows(rows, export, ids, input_sha):
    seen = set()
    for row in rows:
        article = row["article_id"]
        if (
            article not in ids
            or row["question_id"] != ids[article]
            or row["condition"] != "B"
            or row["dataset"] != export["dataset"]
            or row["batch"] != export["batch"]
            or row["config_sha256"] != export["config_sha256"]
            or row["input_sha256"] != input_sha
            or row["dtype"] != "float32"
            or row["reader_device"] != "cuda:0"
            or not 0 <= row["context_tokens"] <= 400
            or not 0 < row["input_tokens"] <= 512
            or any(node["layer"] != 0 for node in row["selected_nodes"])
        ):
            raise ValueError(f"Invalid prediction row for {article}")
        if article in seen:
            raise ValueError(f"Duplicate prediction row for {article}")
        seen.add(article)
    return seen


def submit(repo, root, task, batch):
    owner = kaggle_owner()
    old, job = job_paths(repo, root, task, batch)
    export, ids = expected_ids(old)
    input_sha = sha(old / "local/kaggle-input/test_export.json")
    previous = job / "predictions.jsonl"
    prior_rows = (
        []
        if not previous.exists()
        else [json.loads(line) for line in previous.read_text(encoding="utf-8").splitlines()]
    )
    skipped = validate_rows(prior_rows, export, ids, input_sha)
    if len(skipped) == len(ids):
        return None
    mirror = job / "publication.json"
    publication = read(mirror if mirror.exists() else old / "publication.json")
    if publication["input_sha256"] != input_sha or not publication["dataset"].startswith(
        owner + "/"
    ):
        raise ValueError("Published dataset does not match local export")
    kernel = job / "kernel"
    kernel.mkdir(parents=True, exist_ok=True)
    code = source(repo).replace("EXPORT_SHA256_PLACEHOLDER", input_sha)
    code = code.replace("SKIP_ARTICLES = ()", f"SKIP_ARTICLES = {tuple(sorted(skipped))!r}")
    (kernel / "kaggle_bm25_openqa.py").write_text(code, encoding="utf-8")
    kernel_id = f"{owner}/raptor-longbench-{task}-bm25-batch-{batch}"
    write(
        kernel / "kernel-metadata.json",
        {
            "id": kernel_id,
            "title": f"RAPTOR LongBench {task} BM25 batch {batch}",
            "code_file": "kaggle_bm25_openqa.py",
            "language": "python",
            "kernel_type": "script",
            "is_private": "true",
            "enable_gpu": "true",
            "machine_shape": "NvidiaTeslaT4",
            "enable_internet": "true",
            "dataset_sources": [publication["dataset"]],
            "kernel_sources": [],
            "competition_sources": [],
            "model_sources": [],
        },
    )
    code, detail = kaggle(
        ["kernels", "push", "--timeout", "1800", "--accelerator", "NvidiaTeslaT4"],
        kernel,
        tolerate=True,
    )
    if re.search(r"Maximum batch|\b429\b", detail):
        return "queue_full"
    if code:
        raise RuntimeError(f"Kernel push failed for {task}/{batch}: {detail[-800:]}")
    version = re.search(r"Kernel version (\d+) successfully pushed", detail)
    link = re.search(r"https://www\.kaggle\.com/code/([\w-]+/[\w-]+)", detail)
    if not version or not link or not link[1].startswith(owner + "/"):
        raise RuntimeError(f"Cannot parse submission: {detail[-800:]}")
    receipt = {
        "kernel": link[1],
        "version": int(version[1]),
        "input_sha256": input_sha,
        "skipped": len(skipped),
    }
    write(job / "submission.json", receipt)
    print(f"Submitted {link[1]} v{version[1]} ({len(skipped)}/50 done)", flush=True)
    return receipt


def collect(repo, root, task, batch):
    old, job = job_paths(repo, root, task, batch)
    receipt_path = job / "submission.json"
    if not receipt_path.exists():
        return False
    receipt = read(receipt_path)
    code, status = kaggle(["kernels", "status", receipt["kernel"]], tolerate=True)
    if code:
        return False
    if not re.search(r"\b(COMPLETE|ERROR|FAILED|CANCELLED|CANCELED)\b", status):
        return False
    version = receipt["version"]
    out = job / f"v{version}"
    out.mkdir(parents=True, exist_ok=True)
    _, logs = kaggle(["kernels", "logs", receipt["kernel"]], tolerate=True)
    (out / "execution.log").write_text(logs, encoding="utf-8")
    kaggle(
        ["kernels", "output", f"{receipt['kernel']}/{version}", "--force", "--quiet"],
        out,
        tolerate=True,
    )
    predictions = out / "bm25_predictions.jsonl"
    checks_path = out / "bm25_checks.json"
    if not predictions.exists() or not checks_path.exists():
        raise RuntimeError(f"No usable output for {task}/{batch} v{version}; inspect {out}")
    checks = read(checks_path)
    new = [json.loads(line) for line in predictions.read_text(encoding="utf-8").splitlines()]
    export, ids = expected_ids(old)
    input_sha = receipt["input_sha256"]
    if checks["input_sha256"] != input_sha or checks["written_questions"] != len(new):
        raise ValueError("Kaggle output contract mismatch")
    validate_rows(new, export, ids, input_sha)
    previous = job / "predictions.jsonl"
    prior = (
        []
        if not previous.exists()
        else [json.loads(line) for line in previous.read_text(encoding="utf-8").splitlines()]
    )
    combined = {row["article_id"]: row for row in prior}
    for row in new:
        if row["article_id"] in combined:
            raise ValueError("Kaggle re-ran a completed question")
        combined[row["article_id"]] = row
    rows = [combined[article] for article in ids if article in combined]
    validate_rows(rows, export, ids, input_sha)
    previous.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8"
    )
    receipt_path.rename(out / "submission.json")
    print(f"Archived {task}/{batch}: {len(rows)}/50", flush=True)
    return len(rows) == len(ids)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--tasks", nargs="+", choices=TASKS, default=TASKS)
    parser.add_argument("--batches", nargs="+", type=int, default=list(BATCHES))
    args = parser.parse_args()
    if any(batch not in BATCHES for batch in args.batches):
        parser.error("batches must be in 1..4")
    repo, root = args.repo.resolve(), args.out.resolve()
    jobs = [(task, batch) for batch in args.batches for task in args.tasks]
    root.mkdir(parents=True, exist_ok=True)
    for _ in range(1440):
        complete = set()
        active = 0
        for task, batch in jobs:
            old, job = job_paths(repo, root, task, batch)
            export, ids = expected_ids(old)
            checkpoint_path = job / "predictions.jsonl"
            rows = (
                []
                if not checkpoint_path.exists()
                else [
                    json.loads(line)
                    for line in checkpoint_path.read_text(encoding="utf-8").splitlines()
                ]
            )
            done = validate_rows(
                rows, export, ids, sha(old / "local/kaggle-input/test_export.json")
            )
            if len(done) == len(ids):
                complete.add((task, batch))
            elif (job / "submission.json").exists():
                if not collect(repo, root, task, batch):
                    active += 1
        if len(complete) == len(jobs):
            print(f"Completed {len(jobs)} selected BM25 batches", flush=True)
            return
        for task, batch in jobs:
            if active >= 2:
                break
            job = root / task / f"batch-{batch}"
            if (task, batch) in complete or (job / "submission.json").exists():
                continue
            receipt = submit(repo, root, task, batch)
            if receipt == "queue_full":
                break
            if receipt:
                active += 1
        time.sleep(30)
    raise RuntimeError("BM25 monitoring deadline reached")


if __name__ == "__main__":
    main()
