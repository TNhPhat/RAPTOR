"""Run UnifiedQA FP32 on one merged paper dataset, skipping oversized nodes."""

import hashlib
import json
import time
from pathlib import Path
from zipfile import ZipFile

MERGED_SHA256 = "MERGED_SHA256_PLACEHOLDER"
SKIP_QUESTIONS = ()


def sha(path):
    """Return the exact SHA-256 digest of a Kaggle input file."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def checked(path, expected):
    """Return a file only when it matches the frozen input digest."""
    if sha(path) != expected:
        raise ValueError(f"Wrong SHA-256 for {path.name}")
    return path


def pack(tokenizer, question, nodes, ranking, reader):
    """Fill the reader budget with ranked nodes that fit, recording skipped nodes."""
    base = tokenizer(question.lower(), truncation=False)["input_ids"]
    if len(base) > reader["input_tokens"]:
        raise ValueError("Question exceeds UnifiedQA input limit")
    context, ids, trace, skipped, context_tokens = "", base, [], [], 0
    for index, score in ranking[:100]:
        node = nodes[index]
        candidate = (context + "\n\n" + node["text"] if context else node["text"]).lower()
        full = question.lower() + r" \n " + candidate
        proposed = tokenizer(full, truncation=False, verbose=False)["input_ids"]
        length = len(
            tokenizer(candidate, add_special_tokens=False, truncation=False, verbose=False)[
                "input_ids"
            ]
        )
        if len(proposed) > reader["input_tokens"] or length > reader["context_tokens"]:
            skipped.append({"id": node["id"], "layer": node["layer"], "score": float(score)})
            continue
        context, ids, context_tokens = candidate, proposed, length
        trace.append({"id": node["id"], "layer": node["layer"], "score": float(score)})
    if not trace:
        raise ValueError("No retrieved node fits the reader budget")
    return ids, trace, skipped, context_tokens


def rank(nodes, vectors, query):
    """Sort every tree node by cosine similarity to the question vector."""
    import numpy as np

    scores = (
        vectors @ query / np.maximum(np.linalg.norm(vectors, axis=1) * np.linalg.norm(query), 1e-12)
    )
    return sorted(enumerate(scores), key=lambda item: (-item[1], nodes[item[0]]["id"]))


def locate_input():
    """Find the merged tree archive, extracting it if Kaggle did not do so."""
    root = Path("/kaggle/input")
    matches = list(root.rglob("merged_export.json"))
    if len(matches) == 1:
        export = json.loads(matches[0].read_text(encoding="utf-8"))
        first = export["documents"][0]["id"]
        if (matches[0].parent / f"{first}-tree.json").exists():
            return matches[0]
    if matches:
        raise ValueError("More than one merged export is mounted")
    folder = Path("/kaggle/working/merged-input")
    folder.mkdir(parents=True, exist_ok=True)
    parts_manifests = list(root.rglob("parts.json"))
    if len(parts_manifests) == 1:
        parts = json.loads(parts_manifests[0].read_text(encoding="utf-8"))
        combined = folder / "merged-trees.zip"
        with combined.open("wb") as stream:
            for item in parts["parts"]:
                source = checked(parts_manifests[0].parent / item["name"], item["sha256"])
                if source.stat().st_size != item["bytes"]:
                    raise ValueError(f"Changed archive part size: {item['name']}")
                with source.open("rb") as chunk:
                    while block := chunk.read(1024 * 1024):
                        stream.write(block)
        checked(combined, parts["archive_sha256"])
        archive_path = combined
    else:
        archives = list(root.rglob("raptor-paper-*-merged-trees.zip"))
        if len(archives) != 1:
            raise ValueError("Expected one complete archive or one parts manifest")
        archive_path = archives[0]
    with ZipFile(archive_path) as archive:
        unsafe = (
            name.startswith(("/", "\\")) or ".." in Path(name).parts for name in archive.namelist()
        )
        if any(unsafe):
            raise ValueError("Unsafe archive member path")
        archive.extractall(folder)
    return folder / "merged_export.json"


def main():
    """Read all observed questions once and checkpoint every answer as JSONL."""
    import numpy as np
    import torch
    import yaml
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    deadline = time.monotonic() + 10800
    export_path = locate_input()
    export = json.loads(checked(export_path, MERGED_SHA256).read_text(encoding="utf-8"))
    folder = export_path.parent
    config = yaml.safe_load(checked(folder / "final.yaml", export["config_sha256"]).read_bytes())
    reader = config["reader"]
    if (
        export["dataset"] not in ("qasper", "narrativeqa", "hotpotqa", "2wikimqa")
        or export["cohort"] != f"{export['dataset']}/report"
        or export["variant"] != "skip_oversized_nodes_top_100"
        or export["tree_seed"] != 42
        or config["dataset"]["name"]
        != (export["dataset"] if export["dataset"] in ("qasper", "narrativeqa") else "quality")
        or config["dataset"]["manifest_sha256"] != export["frozen_manifest_sha256"]
        or reader["dtype"] != "float32"
        or reader["context_tokens"] != 400
        or reader["input_tokens"] != 512
        or not torch.cuda.is_available()
    ):
        raise ValueError("Unexpected merged export or reader configuration")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    tokenizer = AutoTokenizer.from_pretrained(reader["model"], revision=reader["revision"])
    model = AutoModelForSeq2SeqLM.from_pretrained(
        reader["model"],
        revision=reader["revision"],
        torch_dtype=torch.float32,
        device_map={"": 0},
        low_cpu_mem_usage=True,
        weights_only=True,
    ).eval()
    if {parameter.dtype for parameter in model.parameters()} != {torch.float32}:
        raise ValueError("Reader is not FP32")
    skipped_questions = set(SKIP_QUESTIONS)
    all_questions = set()
    for item in export["documents"]:
        tree = json.loads(
            checked(folder / f"{item['id']}-tree.json", item["sha256"]).read_text(encoding="utf-8")
        )
        for question in tree["questions"]:
            if question["id"] in all_questions:
                raise ValueError("Duplicate question in merged export")
            all_questions.add(question["id"])
    if not skipped_questions <= all_questions or len(all_questions) != export["observed_questions"]:
        raise ValueError("Resume IDs or question count differ from merged export")
    provenance = {
        "dataset": export["dataset"],
        "cohort": export["cohort"],
        "tree_seed": export["tree_seed"],
        "config_sha256": export["config_sha256"],
        "merged_export_sha256": MERGED_SHA256,
        "packing_policy": "skip_oversized_nodes_top_100",
        "reader": reader["model"],
        "reader_revision": reader["revision"],
        "reader_device": "cuda:0",
        "dtype": "float32",
    }
    output = Path("/kaggle/working")
    written = 0
    with (output / "predictions-d-skip.jsonl").open("w", encoding="utf-8") as stream:
        for item in export["documents"]:
            article = item["id"]
            tree = json.loads(
                checked(folder / f"{article}-tree.json", item["sha256"]).read_text(encoding="utf-8")
            )
            nodes = tree["nodes"]
            arrays = {
                name: np.load(checked(folder / name, expected), allow_pickle=False)
                for name, expected in tree["files"].items()
            }
            vectors = arrays[f"{article}-nodes.npy"]
            queries = arrays[f"{article}-queries.npy"]
            if (
                tree["id"] != article
                or len(queries) != len(tree["questions"])
                or vectors.shape != (len(nodes), config["embedding"]["dimensions"])
                or queries.shape != (len(tree["questions"]), config["embedding"]["dimensions"])
                or not np.isfinite(vectors).all()
                or not np.isfinite(queries).all()
            ):
                raise ValueError(f"Invalid tree arrays for {article}")
            for question, query in zip(tree["questions"], queries, strict=True):
                if question["id"] in skipped_questions:
                    continue
                if time.monotonic() >= deadline:
                    break
                if question["options"]:
                    raise ValueError(f"Unexpected options for {question['id']}")
                started = time.perf_counter()
                ids, trace, rejected, context_tokens = pack(
                    tokenizer, question["question"], nodes, rank(nodes, vectors, query), reader
                )
                tokens = torch.tensor([ids], device="cuda:0")
                with torch.inference_mode():
                    generated = model.generate(
                        input_ids=tokens,
                        attention_mask=torch.ones_like(tokens),
                        max_new_tokens=reader["max_new_tokens"],
                        do_sample=False,
                    )
                row = {
                    **provenance,
                    "source_batch": item["source_batch"],
                    "source_tree_sha256": item["sha256"],
                    "article_id": article,
                    "question_id": question["id"],
                    "condition": "D",
                    "generated_text": tokenizer.decode(generated[0], skip_special_tokens=True),
                    "input_tokens": len(ids),
                    "context_tokens": context_tokens,
                    "output_tokens": len(generated[0]),
                    "selected_nodes": trace,
                    "skipped_nodes": rejected,
                    "reader_seconds": time.perf_counter() - started,
                }
                stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
                stream.flush()
                written += 1
            print(f"{article}: D answers checkpointed", flush=True)
            if time.monotonic() >= deadline:
                break
    checks = {
        **provenance,
        "expected_questions": len(all_questions),
        "skipped_questions": len(skipped_questions),
        "written_questions": written,
        "status": (
            "complete"
            if written + len(skipped_questions) == len(all_questions)
            else "soft_deadline"
        ),
    }
    (output / "checks-d-skip.json").write_text(json.dumps(checks, indent=2), encoding="utf-8")
    print(json.dumps(checks), flush=True)


if __name__ == "__main__":
    main()
