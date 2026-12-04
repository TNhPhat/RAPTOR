"""Run all frozen paper-tree batches with resumable per-document checkpoints."""

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
from pathlib import Path


def sha(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--dataset", choices=("qasper", "narrativeqa"), required=True)
    parser.add_argument("--role", choices=("pilot", "report"), required=True)
    parser.add_argument("--batch-size", type=int, required=True)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--start-batch", type=int, default=1)
    parser.add_argument("--stop-batch", type=int)
    parser.add_argument("--max-calls", type=int)
    parser.add_argument("--max-input-tokens", type=int)
    parser.add_argument("--max-output-tokens", type=int)
    args = parser.parse_args()
    if min(args.batch_size, args.workers, args.start_batch) < 1:
        parser.error("batch-size, workers, and start-batch must be positive")
    repo, out = args.repo.resolve(), args.out.resolve()
    manifest_path = repo / "data/paper_benchmarks_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    articles = manifest["datasets"][args.dataset]["selection"][args.role]["articles"]
    total = math.ceil(len(articles) / args.batch_size)
    last = args.stop_batch or total
    if not 1 <= args.start_batch <= last <= total:
        parser.error(f"batch range must be within 1..{total}")
    env = os.environ.copy()
    env.update(
        PYTHONPATH=str(repo / "src"),
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        TOKENIZERS_PARALLELISM="false",
        # Large NarrativeQA stories use UMAP's NN-descent path, which requires
        # Numba intrinsics unavailable when JIT is disabled.
        NUMBA_DISABLE_JIT="0" if args.dataset == "narrativeqa" else "1",
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        NUMBA_NUM_THREADS="1",
        RAPTOR_CLUSTER_WORKERS="1",
        PYTHONUTF8="1",
    )
    for number in range(args.start_batch, last + 1):
        expected = [
            item["article_id"]
            for item in articles[(number - 1) * args.batch_size : number * args.batch_size]
        ]
        batch_dir = out / f"batch-{number}"
        export_path = batch_dir / "local/kaggle-input/test_export.json"
        if export_path.exists():
            export = json.loads(export_path.read_text(encoding="utf-8"))
            if (
                export["frozen_manifest_sha256"] != sha(manifest_path)
                or export["cohort"] != f"{args.dataset}/{args.role}"
                or export["batch"] != number
                or [item["id"] for item in export["documents"]] != expected
            ):
                raise ValueError(f"Frozen batch export changed: {batch_dir}")
            print(
                f"{args.dataset}/{args.role} batch {number}/{total}: verified export reused",
                flush=True,
            )
            continue
        command = [
            sys.executable,
            str(repo / "scripts/paper_build.py"),
            "--repo",
            str(repo),
            "--out",
            str(batch_dir / "local"),
            "--dataset",
            args.dataset,
            "--role",
            args.role,
            "--batch",
            str(number),
            "--batch-size",
            str(args.batch_size),
            "--workers",
            str(args.workers),
        ]
        for flag, value in (
            ("--max-calls", args.max_calls),
            ("--max-input-tokens", args.max_input_tokens),
            ("--max-output-tokens", args.max_output_tokens),
        ):
            if value is not None:
                command.extend([flag, str(value)])
        print(f"{args.dataset}/{args.role} batch {number}/{total}: building", flush=True)
        subprocess.run(command, cwd=repo, env=env, check=True)
        export = json.loads(export_path.read_text(encoding="utf-8"))
        if [item["id"] for item in export["documents"]] != expected:
            raise ValueError(f"Built batch differs from manifest: {batch_dir}")
        print(f"{args.dataset}/{args.role} batch {number}/{total}: complete", flush=True)


if __name__ == "__main__":
    main()
