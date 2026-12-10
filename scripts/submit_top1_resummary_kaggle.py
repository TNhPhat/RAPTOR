"""Publish compact top-1 summary patches and run one new Kaggle reader per dataset."""

import argparse
import hashlib
import json
import re
import subprocess
from pathlib import Path

from run_paper_kaggle_queue import account_environment


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def cli(args, env, cwd):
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
        raise RuntimeError(f"Kaggle {' '.join(args[:2])}: {output[-1000:]}")
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("publish", "submit", "status", "collect"))
    parser.add_argument("--repo", required=True, type=Path)
    parser.add_argument(
        "--dataset", choices=("qasper", "narrativeqa", "hotpotqa", "2wikimqa"), required=True
    )
    parser.add_argument("--account-file", required=True, type=Path)
    parser.add_argument("--owner", required=True, help="Kaggle username matching the account file")
    args = parser.parse_args()
    owner = args.owner.strip()
    if not re.fullmatch(r"[A-Za-z0-9_-]+", owner):
        parser.error("--owner must be a Kaggle username")
    repo = args.repo.resolve()
    run = repo / "runs/resummarized-top1-2026-12-07" / args.dataset
    patch_path = run / "patches.json"
    patches = json.loads(patch_path.read_text(encoding="utf-8"))
    expected = {qid for item in patches["patches"] for qid in item["affected_question_ids"]}
    if len(expected) != sum(len(item["affected_question_ids"]) for item in patches["patches"]):
        raise ValueError("Patch question IDs overlap")
    patch_sha = sha(patch_path)
    merged = repo / "runs/merged-skip-2026-12-07" / args.dataset
    merged_sha = sha(merged / "merged_export.json")
    patch_ref = f"{owner}/raptor-{args.dataset}-top1-resummary-20261207"
    kernel_ref = f"{owner}/raptor-{args.dataset}-d-top1-resummary"
    if args.dataset == "qasper":
        kernel_ref += "-run2"
    env = account_environment(args.account_file.resolve(), owner)
    if args.action == "publish":
        stage = run / "dataset-stage"
        stage.mkdir(parents=True, exist_ok=True)
        (stage / "patches.json").write_bytes(patch_path.read_bytes())
        write(
            stage / "dataset-metadata.json",
            {
                "id": patch_ref,
                "title": f"RAPTOR {args.dataset} top1 compact summaries",
                "subtitle": "Private derived node summaries for a controlled reader rerun",
                "description": "Private benchmark-derived text; original source rights apply.",
                "licenses": [{"name": "other"}],
                "isPrivate": True,
            },
        )
        output = cli(["datasets", "create", "-p", str(stage), "--quiet"], env, repo)
        write(run / "publication.json", {"dataset": patch_ref, "patch_sha256": patch_sha})
        print(output)
        return
    publication = json.loads((run / "publication.json").read_text(encoding="utf-8"))
    if publication["patch_sha256"] != patch_sha:
        raise ValueError("Published patch hash differs from current patch")
    if args.action == "submit":
        stage = run / "kernel-stage"
        stage.mkdir(parents=True, exist_ok=True)
        source = (repo / "scripts/kaggle_top1_resummary_reader.py").read_text(encoding="utf-8")
        if (
            source.count("MERGED_SHA256_PLACEHOLDER") != 1
            or source.count("PATCH_SHA256_PLACEHOLDER") != 1
        ):
            raise ValueError("Unexpected reader template")
        (stage / "kaggle_top1_resummary_reader.py").write_text(
            source.replace("MERGED_SHA256_PLACEHOLDER", merged_sha).replace(
                "PATCH_SHA256_PLACEHOLDER", patch_sha
            ),
            encoding="utf-8",
        )
        (stage / "kaggle_merged_skip_reader.py").write_bytes(
            (repo / "scripts/kaggle_merged_skip_reader.py").read_bytes()
        )
        write(
            stage / "kernel-metadata.json",
            {
                "id": kernel_ref,
                "title": f"RAPTOR {args.dataset} D top1 resummary"
                + (" run2" if args.dataset == "qasper" else ""),
                "code_file": "kaggle_top1_resummary_reader.py",
                "language": "python",
                "kernel_type": "script",
                "is_private": "true",
                "enable_gpu": "true",
                "machine_shape": "NvidiaTeslaT4",
                "enable_internet": "true",
                "dataset_sources": [f"{owner}/{args.dataset}", patch_ref],
                "kernel_sources": [],
                "competition_sources": [],
                "model_sources": [],
            },
        )
        output = cli(
            [
                "kernels",
                "push",
                "--timeout",
                "10800",
                "--accelerator",
                "NvidiaTeslaT4",
                "-p",
                str(stage),
            ],
            env,
            repo,
        )
        version = re.search(r"Kernel version (\d+) successfully pushed", output)
        if not version:
            raise ValueError(f"Could not parse kernel version: {output[-500:]}")
        write(
            run / "submission.json",
            {
                "kernel": kernel_ref,
                "version": int(version[1]),
                "dataset": patch_ref,
                "patch_sha256": patch_sha,
                "merged_export_sha256": merged_sha,
                "expected_questions": len(expected),
            },
        )
        print(output)
        return
    submission = json.loads((run / "submission.json").read_text(encoding="utf-8"))
    status = cli(["kernels", "status", kernel_ref], env, repo)
    print(status)
    if args.action == "status" or "COMPLETE" not in status:
        return
    folder = run / f"v{submission['version']}"
    folder.mkdir(exist_ok=True)
    print(cli(["kernels", "output", kernel_ref, "-p", str(folder), "--force"], env, repo))
    checks = json.loads((folder / "checks-d-resummary.json").read_text(encoding="utf-8"))
    if (
        checks["status"] != "complete"
        or checks["expected_questions"] != len(expected)
        or checks["written_questions"] != len(expected)
        or checks["patch_sha256"] != patch_sha
    ):
        raise ValueError("Kaggle reader did not cover every affected question")
    seen = set()
    with (folder / "predictions-d-resummary.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            qid = row["question_id"]
            if (
                qid in seen
                or qid not in expected
                or row["input_tokens"] > 512
                or row["selected_nodes"][0]["id"] != row["patch_node_id"]
                or row["patch_sha256"] != patch_sha
            ):
                raise ValueError("Invalid reader answer row")
            seen.add(qid)
    if seen != expected:
        raise ValueError("Reader output misses affected question IDs")
    write(
        run / "receipt.json",
        {
            "kernel": kernel_ref,
            "version": submission["version"],
            "questions": len(seen),
            "predictions_sha256": sha(folder / "predictions-d-resummary.jsonl"),
            "checks_sha256": sha(folder / "checks-d-resummary.json"),
        },
    )
    print(f"COLLECTED {args.dataset} {len(seen)} questions")


if __name__ == "__main__":
    main()
