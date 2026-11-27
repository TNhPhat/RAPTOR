"""Freeze and read the versioned Lab 03 benchmark selection."""

import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path
from shutil import copyfileobj
from tempfile import NamedTemporaryFile, TemporaryDirectory
from zipfile import ZipFile

from .config import LONGBENCH_DATASETS, Example
from .data import examples_from_records
from .io import parse_jsonl, write_json

SCHEMA_VERSION = 2
SEED = 42
ARTICLE_COUNT = 18
QUALITY_REVISION = "f84977c40dbfef70c9cab48037b7becfc8e45f73"
LONGBENCH_REVISION = "5e628be450b7e67fb7ae6e201bd6d8f7056f7672"
QUALITY_RELEASE = {
    "version": "1.0.1",
    "revision": QUALITY_REVISION,
    "url": (
        f"https://raw.githubusercontent.com/nyu-mll/quality/{QUALITY_REVISION}/"
        "data/v1.0.1/QuALITY.v1.0.1.zip"
    ),
    "sha256": "58552970c3dc4fe199654579e9f74139becd90fca61ddc2eb0b0d82cbb437341",
}
LONGBENCH_RELEASE = {
    "version": "LongBench v1",
    "revision": LONGBENCH_REVISION,
    "url": f"https://huggingface.co/datasets/zai-org/LongBench/resolve/{LONGBENCH_REVISION}/data.zip",
    "sha256": "cb45b11a4133c6bc1d6a44b0f8e701335ff1e543195db1103472e575857f7f64",
}


def _check_archive(path: Path, release: dict) -> dict:
    with path.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual != release["sha256"]:
        raise ValueError(
            f"{path.name} SHA-256 mismatch: expected {release['sha256']}, got {actual}"
        )
    return {**release, "bytes": path.stat().st_size}


def _file_info(blob: bytes) -> dict:
    return {"sha256": hashlib.sha256(blob).hexdigest(), "bytes": len(blob)}


def _publish(staged: Path, destination: Path) -> None:
    """Use the destination directory ACL when moving out of private staging on Windows."""
    with NamedTemporaryFile(dir=destination.parent, delete=False) as stream:
        temporary = Path(stream.name)
    try:
        with staged.open("rb") as source, temporary.open("wb") as target:
            copyfileobj(source, target)
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)


def _articles(examples: list[Example]) -> list[dict]:
    groups = defaultdict(list)
    for example in examples:
        groups[example.group].append(example.id)
    return [
        {"article_id": group, "question_ids": sorted(questions)}
        for group, questions in sorted(groups.items())
    ]


def _freeze_split(
    stage: Path, archive: ZipFile, member: str, dataset: str, split: str, selected: set[str] | None
) -> tuple[dict, list[dict]]:
    original = archive.read(member)
    if selected is None:
        frozen = original
    else:
        by_article = defaultdict(list)
        for line in original.splitlines(keepends=True):
            if line.strip():
                row = json.loads(line)
                by_article[str(row["article_id"])].append(line.rstrip(b"\r\n") + b"\n")
        frozen = b"".join(line for group in sorted(selected) for line in by_article[group])
    examples = examples_from_records(parse_jsonl(frozen.decode("utf-8-sig")), dataset)
    articles = _articles(examples)
    if selected is not None and {item["article_id"] for item in articles} != selected:
        raise ValueError(f"Selected {dataset}/{split} articles do not match the archive")
    filename = f"{dataset}-{split}.jsonl"
    (stage / filename).write_bytes(frozen)
    return {
        "upstream": {"member": member, **_file_info(original)},
        "frozen": {"path": filename, **_file_info(frozen)},
    }, articles


def _quality_cohorts(stage: Path, archive: ZipFile) -> dict:
    members = {split: f"QuALITY.v1.0.1.htmlstripped.{split}" for split in ("train", "dev")}
    rows = {
        split: parse_jsonl(archive.read(member).decode("utf-8-sig"))
        for split, member in members.items()
    }
    training_ids = {str(row["article_id"]) for row in rows["train"]}
    training_text = {row["article"] for row in rows["train"]}
    report_pool = {
        str(row["article_id"])
        for row in rows["dev"]
        if str(row["article_id"]) not in training_ids and row["article"] not in training_text
    }
    files, cohorts = {}, {}
    for role, split, pool in (
        ("validation", "train", training_ids),
        ("report", "dev", report_pool),
    ):
        selected = set(random.Random(SEED).sample(sorted(pool), ARTICLE_COUNT))
        files[split], articles = _freeze_split(
            stage, archive, members[split], "quality", split, selected
        )
        cohorts[role] = {"official_split": split, "articles": articles}
    return {"release": "quality", "unit": "article", "files": files, "cohorts": cohorts}


def freeze(quality_archive: Path, longbench_archive: Path, output: Path) -> dict:
    """Publish the four frozen JSONL files and their manifest after verification."""
    names = [
        "quality-train.jsonl",
        "quality-dev.jsonl",
        "hotpotqa-test.jsonl",
        "2wikimqa-test.jsonl",
    ]
    for path in [output, *(output.parent / name for name in names)]:
        if path.exists():
            raise ValueError(f"Frozen output already exists: {path}")
    releases = {
        "quality": _check_archive(quality_archive, QUALITY_RELEASE),
        "longbench": _check_archive(longbench_archive, LONGBENCH_RELEASE),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as directory:
        stage = Path(directory)
        with ZipFile(quality_archive) as archive:
            datasets = {"quality": _quality_cohorts(stage, archive)}
        with ZipFile(longbench_archive) as archive:
            for dataset in LONGBENCH_DATASETS:
                file, articles = _freeze_split(
                    stage, archive, f"data/{dataset}.jsonl", dataset, "test", None
                )
                datasets[dataset] = {
                    "release": "longbench",
                    "unit": "context_bundle_sha256",
                    "files": {"test": file},
                    "cohorts": {"report": {"official_split": "test", "articles": articles}},
                }
        value = {
            "schema_version": SCHEMA_VERSION,
            "seed": SEED,
            "sampling": {
                "quality": "Random(seed).sample(sorted(eligible article IDs), 18) per cohort",
                "quality_question_ids": "Official question_unique_id from both writers",
                "quality_report_exclusions": "Train article ID or exact article text",
                "longbench": "All test examples. Group ID is SHA-256 of the UTF-8 context.",
            },
            "releases": releases,
            "datasets": datasets,
        }
        write_json(stage / "manifest.json", value)
        published = []
        try:
            for name in names:
                path = output.parent / name
                _publish(stage / name, path)
                published.append(path)
            _publish(stage / "manifest.json", output)
        except OSError:
            for path in published:
                path.unlink(missing_ok=True)
            raise
    return value


def load_cohort(path: Path, manifest: dict, dataset: str, cohort: str) -> list[Example]:
    """Load exactly the IDs in one cohort from a manifest-pinned payload."""
    try:
        entry = manifest["datasets"][dataset]
        selection = entry["cohorts"][cohort]
        frozen = entry["files"][selection["official_split"]]["frozen"]
    except KeyError as error:
        raise ValueError(f"No frozen cohort {dataset}/{cohort} in {path.name}") from error
    filename = frozen["path"]
    if Path(filename).name != filename or not filename.endswith(".jsonl"):
        raise ValueError(f"Invalid frozen payload path: {filename}")
    payload = path.parent / filename
    if not payload.is_file():
        raise ValueError(f"Missing frozen payload: {payload}. Place it next to {path.name}.")
    blob = payload.read_bytes()
    if _file_info(blob) != {"sha256": frozen["sha256"], "bytes": frozen["bytes"]}:
        raise ValueError(f"Frozen payload SHA-256 or byte size mismatch: {payload.name}")
    examples = {
        (e.group, e.id): e
        for e in examples_from_records(parse_jsonl(blob.decode("utf-8-sig")), dataset)
    }
    expected = [
        (article["article_id"], question)
        for article in selection["articles"]
        for question in article["question_ids"]
    ]
    if not expected or len(expected) != len(examples) or set(expected) != examples.keys():
        raise ValueError(f"Frozen article or question IDs do not match {dataset}/{cohort}")
    return [examples[key] for key in expected]


def verify(path: Path, manifest: dict) -> dict:
    """Verify every frozen payload and report cohort counts without model access."""
    if manifest.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(f"Use the frozen benchmark manifest at {path}")
    counts = {}
    for dataset, entry in manifest["datasets"].items():
        for cohort, selection in entry["cohorts"].items():
            examples = load_cohort(path, manifest, dataset, cohort)
            counts[f"{dataset}/{cohort}"] = {
                "official_split": selection["official_split"],
                "articles": len({example.group for example in examples}),
                "questions": len(examples),
            }
    return counts
