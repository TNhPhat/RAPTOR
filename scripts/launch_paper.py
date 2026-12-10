"""Publish a frozen paper QA batch to private Kaggle and checkpoint C/D output."""

import argparse
import hashlib
import json
import os
import re
import subprocess
import time
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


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
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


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
    if result.returncode == 0 and "--format" in args and "json" in args:
        stdout = result.stdout.strip()
        start = stdout.find("{")
        detail = stdout[start:] if start >= 0 else stdout
    else:
        detail = (result.stdout + result.stderr).strip()
    if result.returncode and not tolerate:
        raise RuntimeError(f"Kaggle {' '.join(args[:2])}: {detail[-1000:]}")
    return result.returncode, detail


def expected(job):
    source = job / "local/kaggle-input"
    export_path = source / "test_export.json"
    export = read(export_path)
    if sha(source / "final.yaml") != export["config_sha256"]:
        raise ValueError("Changed paper config")
    files = {name: source / name for name in ("test_export.json", "final.yaml")}
    questions = {}
    for item in export["documents"]:
        article = item["id"]
        tree_name = f"{article}-tree.json"
        tree_path = source / tree_name
        if sha(tree_path) != item["sha256"]:
            raise ValueError(f"Changed tree for {article}")
        tree = read(tree_path)
        if tree["id"] != article or len(tree["questions"]) != item["questions"]:
            raise ValueError(f"Changed question count for {article}")
        files[tree_name] = tree_path
        for name, hash_value in tree["files"].items():
            path = source / name
            if sha(path) != hash_value:
                raise ValueError(f"Changed array for {article}")
            files[name] = path
        for question in tree["questions"]:
            if question["id"] in questions or question["options"]:
                raise ValueError(f"Duplicate or non-freeform question {question['id']}")
            questions[question["id"]] = article
    if not questions:
        raise ValueError("No questions in paper batch")
    return export, questions, files


def publication(repo, job, export, files):
    owner = kaggle_owner()
    dataset = export["dataset"]
    role = export["cohort"].split("/")[1]
    batch = export["batch"]
    slug = f"raptor-paper-{dataset}-{role}-b{batch}"
    info = {
        "dataset": f"{owner}/{slug}",
        "input_sha256": sha(files["test_export.json"]),
        "config_sha256": export["config_sha256"],
        "manifest_sha256": export["frozen_manifest_sha256"],
    }
    receipt = job / "publication.json"
    if receipt.exists():
        saved = read(receipt)
        if any(saved[key] != value for key, value in info.items()):
            raise ValueError("Published input receipt differs")
        return saved
    manifest = repo / "data/paper_benchmarks_manifest.json"
    if sha(manifest) != info["manifest_sha256"]:
        raise ValueError("Frozen paper manifest changed")
    stage = job / "dataset-upload"
    stage.mkdir(exist_ok=True)
    archive = stage / f"{slug}.zip"
    with ZipFile(archive, "w", ZIP_DEFLATED) as pack:
        for name, path in files.items():
            pack.write(path, name)
    write(
        stage / "dataset-metadata.json",
        {
            "id": info["dataset"],
            "title": f"RAPTOR {dataset} {role} batch {batch}",
            "subtitle": "Private frozen tree and question inputs for UnifiedQA FP32",
            "description": (
                "Derived RAPTOR trees and questions for manifest-selected research evaluation. "
                "Original source rights apply."
            ),
            "licenses": [{"name": "other"}],
        },
    )
    code, detail = kaggle(
        ["datasets", "status", info["dataset"], "--format", "json"], tolerate=True
    )
    if code:
        if not re.search(r"403|404", detail):
            raise RuntimeError(f"Cannot check dataset: {detail[-500:]}")
        kaggle(["datasets", "create", "--keep-tabular", "--quiet"], stage)
    for _ in range(60):
        code, detail = kaggle(
            ["datasets", "status", info["dataset"], "--format", "json"], tolerate=True
        )
        if not code and json.loads(detail)["status"].lower() == "ready":
            break
        time.sleep(5)
    else:
        raise RuntimeError("Kaggle dataset publication timed out")
    readback = job / "readback"
    readback.mkdir(exist_ok=True)
    kaggle(["datasets", "download", info["dataset"], "--force", "--quiet"], readback)
    with ZipFile(readback / f"{slug}.zip") as pack:
        names = {name for name in pack.namelist() if not name.endswith("/")}
        prefix = "" if names == set(files) else f"{slug}/"
        if names != {prefix + name for name in files}:
            raise ValueError("Kaggle dataset file inventory differs")
        for name, path in files.items():
            if pack.read(prefix + name) != path.read_bytes():
                raise ValueError(f"Kaggle dataset changed {name}")
    info["dataset_version"] = json.loads(detail)["current_version_number"]
    write(receipt, info)
    print(f"Published {info['dataset']} v{info['dataset_version']}", flush=True)
    return info


def validate(rows, export, questions, input_sha):
    pairs = set()
    for row in rows:
        question = row["question_id"]
        key = (question, row["condition"])
        if (
            question not in questions
            or row["article_id"] != questions[question]
            or row["condition"] not in "CD"
            or row["dataset"] != export["dataset"]
            or row["cohort"] != export["cohort"]
            or row["batch"] != export["batch"]
            or row["config_sha256"] != export["config_sha256"]
            or row["input_sha256"] != input_sha
            or row["dtype"] != "float32"
            or row["reader_device"] != "cuda:0"
            or not 0 <= row["context_tokens"] <= 400
            or not 0 < row["input_tokens"] <= 512
            or (row["condition"] == "C" and any(node["layer"] for node in row["selected_nodes"]))
            or key in pairs
        ):
            raise ValueError(f"Invalid C/D prediction {key}")
        pairs.add(key)
    return pairs


def submit(repo, job, export, questions, info, done):
    owner = kaggle_owner()
    template = (repo / "scripts/kaggle_paper_openqa.py").read_text(encoding="utf-8")
    if template.count("EXPORT_SHA256_PLACEHOLDER") != 1:
        raise ValueError("Unexpected Kaggle paper kernel template")
    code = template.replace("EXPORT_SHA256_PLACEHOLDER", info["input_sha256"])
    code = code.replace("SKIP_QUESTIONS = ()", f"SKIP_QUESTIONS = {tuple(sorted(done))!r}")
    stage = job / "kernel"
    stage.mkdir(exist_ok=True)
    (stage / "kaggle_paper_openqa.py").write_text(code, encoding="utf-8")
    dataset = export["dataset"]
    role = export["cohort"].split("/")[1]
    batch = export["batch"]
    kernel = f"{owner}/raptor-{dataset}-{role}-c-d-batch-{batch}"
    write(
        stage / "kernel-metadata.json",
        {
            "id": kernel,
            "title": f"RAPTOR {dataset} {role} C/D batch {batch}",
            "code_file": "kaggle_paper_openqa.py",
            "language": "python",
            "kernel_type": "script",
            "is_private": "true",
            "enable_gpu": "true",
            "machine_shape": "NvidiaTeslaT4",
            "enable_internet": "true",
            "dataset_sources": [info["dataset"]],
            "kernel_sources": [],
            "competition_sources": [],
            "model_sources": [],
        },
    )
    code, detail = kaggle(
        ["kernels", "push", "--timeout", "1800", "--accelerator", "NvidiaTeslaT4"],
        stage,
        tolerate=True,
    )
    if re.search(r"Maximum batch|\b429\b", detail):
        return False
    if code:
        raise RuntimeError(f"Paper kernel push failed: {detail[-800:]}")
    version = re.search(r"Kernel version (\d+) successfully pushed", detail)
    link = re.search(r"https://www\.kaggle\.com/code/([\w-]+/[\w-]+)", detail)
    if not version or not link or not link[1].startswith(owner + "/"):
        raise RuntimeError(f"Cannot parse Kaggle submission: {detail[-800:]}")
    write(
        job / "submission.json",
        {"kernel": link[1], "version": int(version[1]), "skipped": len(done)},
    )
    print(f"Submitted {link[1]} v{version[1]} ({len(done)}/{len(questions)} done)", flush=True)
    return True


def collect(job, export, questions, info):
    receipt = job / "submission.json"
    if not receipt.exists():
        return False
    saved = read(receipt)
    code, status = kaggle(["kernels", "status", saved["kernel"]], tolerate=True)
    if code or not re.search(r"\b(COMPLETE|ERROR|FAILED|CANCELLED|CANCELED)\b", status):
        return False
    out = job / f"v{saved['version']}"
    out.mkdir(exist_ok=True)
    _, logs = kaggle(["kernels", "logs", saved["kernel"]], tolerate=True)
    (out / "execution.log").write_text(logs, encoding="utf-8")
    kaggle(
        ["kernels", "output", f"{saved['kernel']}/{saved['version']}", "--force", "--quiet"],
        out,
        tolerate=True,
    )
    predictions = out / "paper_predictions.jsonl"
    checks_path = out / "paper_checks.json"
    if not predictions.exists() or not checks_path.exists():
        raise RuntimeError(f"No usable paper output; inspect {out}")
    checks = read(checks_path)
    new = [json.loads(line) for line in predictions.read_text(encoding="utf-8").splitlines()]
    if (
        checks["written_questions"] * 2 != len(new)
        or checks["input_sha256"] != info["input_sha256"]
    ):
        raise ValueError("Kaggle paper output contract mismatch")
    validate(new, export, questions, info["input_sha256"])
    checkpoint = job / "predictions.jsonl"
    prior = (
        []
        if not checkpoint.exists()
        else [json.loads(line) for line in checkpoint.read_text(encoding="utf-8").splitlines()]
    )
    combined = {(row["question_id"], row["condition"]): row for row in prior}
    for row in new:
        key = (row["question_id"], row["condition"])
        if key in combined:
            raise ValueError(f"Kaggle reran completed question {key}")
        combined[key] = row
    rows = [
        combined[key]
        for question in questions
        for key in ((question, "C"), (question, "D"))
        if key in combined
    ]
    validate(rows, export, questions, info["input_sha256"])
    checkpoint.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8"
    )
    receipt.rename(out / "submission.json")
    print(
        f"Archived {len(rows) // 2}/{len(questions)} C/D pairs for "
        f"{export['cohort']} batch {export['batch']}",
        flush=True,
    )
    return len(rows) == 2 * len(questions)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--job", type=Path, required=True)
    args = parser.parse_args()
    repo, job = args.repo.resolve(), args.job.resolve()
    export, questions, files = expected(job)
    info = publication(repo, job, export, files)
    # A submitted Kaggle kernel can remain queued longer than one hour.
    # Keep the per-batch monitor alive for up to 24 hours before queue-level retries.
    for _ in range(2880):
        checkpoint = job / "predictions.jsonl"
        rows = (
            []
            if not checkpoint.exists()
            else [json.loads(line) for line in checkpoint.read_text(encoding="utf-8").splitlines()]
        )
        pairs = validate(rows, export, questions, info["input_sha256"])
        done = {qid for qid in questions if (qid, "C") in pairs and (qid, "D") in pairs}
        if len(done) == len(questions):
            print(f"Paper batch complete: {len(done)} paired questions", flush=True)
            return
        if (job / "submission.json").exists():
            collect(job, export, questions, info)
        else:
            submit(repo, job, export, questions, info, done)
        time.sleep(30)
    raise RuntimeError("Paper batch monitoring deadline reached")


if __name__ == "__main__":
    main()
