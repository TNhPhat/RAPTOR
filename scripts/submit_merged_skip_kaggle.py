"""Publish one merged tree dataset and run its skip-overflow reader on Kaggle."""

import argparse
import hashlib
import json
import os
import re
import subprocess
import time
from pathlib import Path

from run_paper_kaggle_queue import account_environment


def cli(args: list[str], env: dict[str, str], cwd: Path) -> str:
    """Run one Kaggle CLI command, raising with credential-free diagnostics."""
    result = subprocess.run(
        ["kaggle", "--no-warn", *args],
        cwd=cwd,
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
        raise RuntimeError(f"kaggle {' '.join(args[:2])}: {output[-1000:]}")
    return output


def write(path: Path, value: dict) -> None:
    """Persist a credential-free JSON receipt."""
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    """Publish, submit, inspect, or collect a merged dataset run."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("publish", "version", "submit", "status", "collect"))
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument(
        "--dataset", choices=("qasper", "narrativeqa", "hotpotqa", "2wikimqa"), required=True
    )
    parser.add_argument("--account-file", type=Path, required=True)
    parser.add_argument("--owner", required=True, help="Kaggle username matching the account file")
    args = parser.parse_args()
    owner = args.owner.strip()
    if not re.fullmatch(r"[A-Za-z0-9_-]+", owner):
        parser.error("--owner must be a Kaggle username")
    repo = args.repo.resolve()
    run = repo / "runs/merged-skip-2026-12-07" / args.dataset
    receipt = json.loads((run / "receipt.json").read_text(encoding="utf-8"))
    dataset_ref = f"{owner}/{args.dataset}"
    kernel_ref = f"{owner}/raptor-{args.dataset}-merged-d-skip-oversized-nodes"
    env = account_environment(args.account_file.resolve(), owner)
    if args.action == "version":
        stage = run / "chunk-upload"
        stage.mkdir(exist_ok=True)
        archive = Path(receipt["archive"])
        parts = []
        with archive.open("rb") as source:
            for number in range((archive.stat().st_size + 8_388_607) // 8_388_608):
                data = source.read(8_388_608)
                name = f"merged-trees.part{number:03d}"
                (stage / name).write_bytes(data)
                parts.append(
                    {"name": name, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
                )
        write(stage / "parts.json", {"archive_sha256": receipt["archive_sha256"], "parts": parts})
        (stage / "merged_export.json").write_bytes((run / "merged_export.json").read_bytes())
        write(
            stage / "dataset-metadata.json",
            {
                "id": dataset_ref,
                "title": f"RAPTOR {args.dataset} merged trees",
                "subtitle": "Private frozen tree input for UnifiedQA FP32 reader comparison",
                "description": "Private derived research trees; original source rights apply.",
                "licenses": [{"name": "other"}],
                "isPrivate": True,
            },
        )
        print(f"Uploading {len(parts)} verified parts for {dataset_ref}", flush=True)
        version_command = ["datasets", "version", "-m", "Upload verified trees", "--quiet"]
        print(cli(version_command, env, stage), flush=True)
        for _ in range(60):
            output = cli(["datasets", "status", dataset_ref, "--format", "json"], env, run)
            start = output.find("{")
            status = json.loads(output[start:])
            if status["status"].lower() == "ready":
                break
            time.sleep(5)
        else:
            raise RuntimeError("Dataset version did not become ready")
        saved = {
            "dataset": dataset_ref,
            "dataset_version": status["current_version_number"],
            "archive_sha256": receipt["archive_sha256"],
            "merged_export_sha256": receipt["merged_export_sha256"],
            "part_count": len(parts),
        }
        write(run / "publication.json", saved)
        print(json.dumps(saved), flush=True)
        return
    if args.action == "publish":
        stage = run / "upload"
        stage.mkdir(exist_ok=True)
        archive = Path(receipt["archive"])
        staged_archive = stage / archive.name
        if not staged_archive.exists():
            os.link(archive, staged_archive)
        write(
            stage / "dataset-metadata.json",
            {
                "id": dataset_ref,
                "title": f"RAPTOR {args.dataset} merged trees",
                "subtitle": "Private frozen tree input for UnifiedQA FP32 reader comparison",
                "description": (
                    "Derived research tree artifacts and questions from the frozen manifest. "
                    "This dataset is private; original source rights apply."
                ),
                "licenses": [{"name": "other"}],
                "isPrivate": True,
            },
        )
        if (run / "publication.json").exists():
            saved = json.loads((run / "publication.json").read_text(encoding="utf-8"))
            if saved["archive_sha256"] != receipt["archive_sha256"]:
                raise ValueError("Published archive digest differs")
            print(json.dumps(saved), flush=True)
            return
        print(f"Uploading private dataset {dataset_ref}", flush=True)
        print(cli(["datasets", "create", "--keep-tabular", "--quiet"], env, stage), flush=True)
        for _ in range(60):
            output = cli(["datasets", "status", dataset_ref, "--format", "json"], env, run)
            start = output.find("{")
            status = json.loads(output[start:])
            if status["status"].lower() == "ready":
                break
            time.sleep(5)
        else:
            raise RuntimeError("Dataset upload did not become ready")
        saved = {
            "dataset": dataset_ref,
            "dataset_version": status["current_version_number"],
            "archive_sha256": receipt["archive_sha256"],
            "merged_export_sha256": receipt["merged_export_sha256"],
        }
        write(run / "publication.json", saved)
        print(json.dumps(saved), flush=True)
        return
    if args.action == "submit":
        publication = json.loads((run / "publication.json").read_text(encoding="utf-8"))
        if publication["archive_sha256"] != receipt["archive_sha256"]:
            raise ValueError("Published archive digest differs")
        source = (repo / "scripts/kaggle_merged_skip_reader.py").read_text(encoding="utf-8")
        if source.count("MERGED_SHA256_PLACEHOLDER") != 1:
            raise ValueError("Unexpected merged reader template")
        stage = run / "kernel"
        stage.mkdir(exist_ok=True)
        (stage / "kaggle_merged_skip_reader.py").write_text(
            source.replace("MERGED_SHA256_PLACEHOLDER", receipt["merged_export_sha256"]),
            encoding="utf-8",
        )
        write(
            stage / "kernel-metadata.json",
            {
                "id": kernel_ref,
                "title": f"RAPTOR {args.dataset} merged D skip oversized nodes",
                "code_file": "kaggle_merged_skip_reader.py",
                "language": "python",
                "kernel_type": "script",
                "is_private": "true",
                "enable_gpu": "true",
                "machine_shape": "NvidiaTeslaT4",
                "enable_internet": "true",
                "dataset_sources": [dataset_ref],
                "kernel_sources": [],
                "competition_sources": [],
                "model_sources": [],
            },
        )
        output = cli(
            ["kernels", "push", "--timeout", "10800", "--accelerator", "NvidiaTeslaT4"],
            env,
            stage,
        )
        version = re.search(r"Kernel version (\d+) successfully pushed", output)
        if not version:
            raise RuntimeError(f"Could not parse notebook version: {output[-500:]}")
        saved = {
            "kernel": kernel_ref,
            "version": int(version[1]),
            "dataset": dataset_ref,
            "merged_export_sha256": receipt["merged_export_sha256"],
        }
        write(run / "submission.json", saved)
        print(json.dumps(saved), flush=True)
        return
    submission = json.loads((run / "submission.json").read_text(encoding="utf-8"))
    output = cli(["kernels", "status", submission["kernel"]], env, run)
    print(output, flush=True)
    if args.action == "status" or not re.search(r"\b(COMPLETE|ERROR|FAILED|CANCELLED)\b", output):
        return
    output_dir = run / f"v{submission['version']}"
    output_dir.mkdir(exist_ok=True)
    (output_dir / "execution.log").write_text(
        cli(["kernels", "logs", submission["kernel"]], env, run), encoding="utf-8"
    )
    kernel_version = f"{submission['kernel']}/{submission['version']}"
    try:
        cli(["kernels", "output", kernel_version, "--force", "--quiet"], env, output_dir)
    except RuntimeError as error:
        # Kaggle CLI can finish downloading and then fail while printing its
        # Unicode progress bar on a Windows code page. Validate the files below.
        if not (
            "charmap" in str(error)
            and (output_dir / "predictions-d-skip.jsonl").exists()
            and (output_dir / "checks-d-skip.json").exists()
        ):
            raise
    prediction_path = output_dir / "predictions-d-skip.jsonl"
    checks_path = output_dir / "checks-d-skip.json"
    if not prediction_path.exists() or not checks_path.exists():
        raise RuntimeError(f"No usable output for {args.dataset}; inspect {output_dir}")
    checks = json.loads(checks_path.read_text(encoding="utf-8"))
    rows = [json.loads(line) for line in prediction_path.read_text(encoding="utf-8").splitlines()]
    questions = [row["question_id"] for row in rows]
    if (
        checks["merged_export_sha256"] != receipt["merged_export_sha256"]
        or checks["written_questions"] != len(rows)
        or len(set(questions)) != len(questions)
        or any(row["condition"] != "D" or row["context_tokens"] <= 0 for row in rows)
    ):
        raise ValueError("Invalid or empty-context D output")
    print(json.dumps(checks), flush=True)


if __name__ == "__main__":
    main()
