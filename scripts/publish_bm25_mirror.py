"""Mirror one frozen LongBench tree batch to a second private Kaggle account."""

import argparse
import hashlib
import json
import re
import subprocess
import time
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from launch_bm25 import expected_ids
from run_paper_kaggle_queue import account_environment


def sha(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def kaggle(args: list[str], env: dict, cwd: Path | None = None, tolerate: bool = False):
    result = subprocess.run(
        ["kaggle", "--no-warn", *args],
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=1200,
    )
    detail = (result.stdout + result.stderr).strip()
    if result.returncode and not tolerate:
        raise RuntimeError(f"Kaggle {' '.join(args[:2])}: {detail[-800:]}")
    return result.returncode, detail


def status(dataset: str, env: dict) -> tuple[int, str]:
    code, detail = kaggle(["datasets", "status", dataset, "--format", "json"], env, tolerate=True)
    if code:
        return code, detail
    start = detail.find("{")
    if start < 0:
        raise ValueError(f"Unexpected Kaggle dataset status: {detail[-250:]}")
    return 0, json.loads(detail[start:])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--account-file", type=Path, required=True)
    parser.add_argument("--owner", required=True)
    parser.add_argument("--task", choices=("hotpotqa", "2wikimqa"), required=True)
    parser.add_argument("--batch", type=int, choices=range(1, 5), required=True)
    args = parser.parse_args()
    repo, out = args.repo.resolve(), args.out.resolve()
    env = account_environment(args.account_file.resolve(), args.owner)
    old = repo / "runs/longbench-frozen-2026-11-28" / args.task / f"batch-{args.batch}"
    export, _ = expected_ids(old)
    source = old / "local/kaggle-input"
    if sha(source / "final.yaml") != export["config_sha256"]:
        raise ValueError("Frozen LongBench config changed")
    files = {path.name: path for path in source.iterdir() if path.is_file()}
    if len(files) != 2 + 3 * 50:
        raise ValueError("Wrong frozen LongBench batch file inventory")
    for item in export["documents"]:
        tree = json.loads((source / f"{item['id']}-tree.json").read_text(encoding="utf-8"))
        for name, expected in tree["files"].items():
            if name not in files or sha(files[name]) != expected:
                raise ValueError(f"Frozen array changed: {name}")
    slug = f"raptor-longbench-{args.task}-bm25-b{args.batch}"
    dataset = f"{args.owner}/{slug}"
    job = out / args.task / f"batch-{args.batch}"
    receipt_path = job / "publication.json"
    input_sha = sha(source / "test_export.json")
    receipt = {
        "dataset": dataset,
        "input_sha256": input_sha,
        "config_sha256": export["config_sha256"],
        "source_publication_sha256": sha(old / "publication.json"),
    }
    if receipt_path.exists():
        prior = json.loads(receipt_path.read_text(encoding="utf-8"))
        if any(prior.get(key) != value for key, value in receipt.items()):
            raise ValueError("Hung mirror receipt differs from frozen source")
        print(f"Verified prior private mirror {dataset}", flush=True)
        return
    stage = job / "dataset-upload"
    stage.mkdir(parents=True, exist_ok=True)
    with ZipFile(stage / f"{slug}.zip", "w", ZIP_DEFLATED) as archive:
        for name, path in files.items():
            archive.write(path, name)
    write(
        stage / "dataset-metadata.json",
        {
            "id": dataset,
            "title": f"RAPTOR LongBench {args.task} BM25 batch {args.batch}",
            "subtitle": "Private frozen tree input for UnifiedQA FP32 BM25 comparison",
            "description": "Derived benchmark trees and questions; original source rights apply.",
            "licenses": [{"name": "other"}],
        },
    )
    code, detail = status(dataset, env)
    if code:
        if not re.search(r"403|404", detail):
            raise RuntimeError(f"Cannot inspect private mirror: {detail[-400:]}")
        kaggle(["datasets", "create", "--keep-tabular", "--quiet"], env, stage)
    for _ in range(60):
        code, detail = status(dataset, env)
        if not code and detail["status"].lower() == "ready":
            break
        time.sleep(5)
    else:
        raise RuntimeError("Private dataset mirror publication timed out")
    readback = job / "readback"
    readback.mkdir(exist_ok=True)
    kaggle(["datasets", "download", dataset, "--force", "--quiet"], env, readback)
    with ZipFile(readback / f"{slug}.zip") as archive:
        names = {name for name in archive.namelist() if not name.endswith("/")}
        prefix = "" if names == set(files) else f"{slug}/"
        if names != {prefix + name for name in files}:
            raise ValueError("Kaggle private mirror inventory differs")
        for name, path in files.items():
            if archive.read(prefix + name) != path.read_bytes():
                raise ValueError(f"Kaggle private mirror changed: {name}")
    receipt["dataset_version"] = detail["current_version_number"]
    write(receipt_path, receipt)
    print(f"Published and byte-verified {dataset} v{receipt['dataset_version']}", flush=True)


if __name__ == "__main__":
    main()
