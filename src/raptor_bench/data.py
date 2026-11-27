"""Official-format dataset adapters; split selection never consults model predictions."""

import hashlib
import random
from collections import defaultdict
from pathlib import Path

from .config import LONGBENCH_DATASETS, Example, Source
from .io import digest, read_json, read_jsonl, write_json


def load_examples(path: Path, dataset: str) -> list[Example]:
    """Read official JSONL during manifest preparation."""
    return examples_from_records(read_jsonl(path), dataset)


def examples_from_records(records: list[dict], dataset: str) -> list[Example]:
    """Adapt official data while keeping gold answers separate from source text."""
    examples = []
    for row in records:
        if dataset == "quality":
            article = row["article"]
            if "<p>" in article or "<br" in article:
                raise ValueError("Use the official HTML-stripped QuALITY release")
            group = str(row["article_id"])
            for index, question in enumerate(row["questions"]):
                label = int(question["gold_label"])
                if label not in range(1, 5):
                    raise ValueError("Invalid QuALITY gold label")
                examples.append(
                    Example(
                        id=question.get("question_unique_id")
                        or f"quality:{row['set_unique_id']}:{index}",
                        dataset=dataset,
                        group=group,
                        question=question["question"],
                        options=question["options"],
                        answers=["ABCD"[label - 1]],
                        hard=bool(question.get("difficult", 0)),
                        sources=[Source(id=group, title=row.get("title", ""), text=article)],
                    )
                )
        elif dataset == "musique":
            if not row.get("answerable", True):
                raise ValueError("Use MuSiQue-Ans; unanswerable instance encountered")
            sources = [
                Source(
                    id=str(p["idx"]), title=p["title"], text=p["title"] + "\n" + p["paragraph_text"]
                )
                for p in row["paragraphs"]
            ]
            # Bundle hash groups identical contexts. Question-family overlap beyond this
            # is a limitation recorded in the protocol, not a claimed solved problem.
            group = digest([s.model_dump() for s in sources])
            examples.append(
                Example(
                    id=f"musique:{row['id']}",
                    dataset=dataset,
                    group=group,
                    question=row["question"],
                    sources=sources,
                    answers=list(dict.fromkeys([row["answer"], *row.get("answer_aliases", [])])),
                )
            )
        elif dataset in LONGBENCH_DATASETS:
            if row["dataset"] != dataset:
                raise ValueError(f"Unexpected LongBench configuration for {dataset}")
            context = row["context"]
            group = hashlib.sha256(context.encode("utf-8")).hexdigest()
            examples.append(
                Example(
                    id=row["_id"],
                    dataset=dataset,
                    group=group,
                    question=row["input"],
                    sources=[Source(id=group, text=context)],
                    answers=row["answers"],
                )
            )
        else:
            raise ValueError(f"Unknown dataset: {dataset}")
    if len({e.id for e in examples}) != len(examples):
        raise ValueError("Duplicate example IDs in dataset")
    by_group = {}
    for example in examples:
        source_hash = digest([s.model_dump() for s in example.sources])
        if by_group.setdefault(example.group, source_hash) != source_hash:
            raise ValueError("Conflicting source text for the same evaluation group")
    return examples


def prepare(
    path: Path,
    output: Path,
    dataset: str,
    split: str,
    role: str,
    size: int,
    seed: int = 42,
    per_group: int = 5,
    excludes: list[Path] | None = None,
) -> dict:
    """Freeze a deterministic sample, excluding source groups from earlier manifests.

    Source split is supplied explicitly because raw filenames are not authoritative.
    Sampling does not use gold labels or difficulty. Existing output is never replaced.
    """
    if output.exists():
        raise ValueError("Manifest exists; use a new filename for a revised protocol")
    if size < 1 or per_group < 1:
        raise ValueError("size and per_group must be positive")
    if split not in {"train", "dev", "validation", "test"}:
        raise ValueError("Unknown official split")
    if role not in {"pilot", "calibration", "final"}:
        raise ValueError("Unknown manifest role")
    if role in {"pilot", "calibration"} and split != "train":
        raise ValueError("Pilot/calibration must use train in this protocol")
    if role == "final" and split not in {"dev", "validation"}:
        raise ValueError("Final must be a labeled held-out dev/validation subset")
    blocked_groups, blocked_sources, blocked_questions, blocked_ids = set(), set(), set(), set()
    exclude_hashes = []
    for excluded in excludes or []:
        previous = read_json(excluded)
        exclude_hashes.append(digest(previous))
        for item in previous["examples"]:
            if item["dataset"] != dataset:
                continue
            blocked_groups.add(item["group"])
            blocked_ids.add(item["id"])
            blocked_sources.add(digest(item["sources"]))
            blocked_questions.add(digest([item["question"], item["sources"]]))
    groups = defaultdict(list)
    exclusions = []
    for example in load_examples(path, dataset):
        if (
            example.group in blocked_groups
            or example.id in blocked_ids
            or digest([s.model_dump() for s in example.sources]) in blocked_sources
            or digest([example.question, [s.model_dump() for s in example.sources]])
            in blocked_questions
        ):
            exclusions.append({"id": example.id, "reason": "earlier_manifest_overlap"})
        else:
            groups[example.group].append(example)
    rng = random.Random(seed)
    group_ids = sorted(groups)
    rng.shuffle(group_ids)
    selected = []
    for group in group_ids:
        candidates = sorted(groups[group], key=lambda e: e.id)
        rng.shuffle(candidates)
        selected.extend(candidates[: min(per_group, size - len(selected))])
        if len(selected) == size:
            break
    if len(selected) != size:
        raise ValueError(f"Only {len(selected)} eligible questions; requested {size}")
    value = {
        "schema_version": 1,
        "dataset": dataset,
        "official_split": split,
        "role": role,
        "seed": seed,
        "per_group": per_group,
        "source_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "excluded_manifest_hashes": exclude_hashes,
        "exclusions": exclusions,
        "examples": [e.model_dump() for e in selected],
    }
    write_json(output, value)
    return value
