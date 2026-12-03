"""Run paired C/D retrieval with frozen UnifiedQA FP32 on paper QA batches."""

import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

EXPORT_SHA256 = "EXPORT_SHA256_PLACEHOLDER"
SKIP_QUESTIONS = ()


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def checked(path, expected):
    if sha(path) != expected:
        raise ValueError(f"Wrong SHA-256 for {path.name}")
    return path


def pack(tokenizer, question, nodes, ranking, reader):
    base = tokenizer(question.lower(), truncation=False)["input_ids"]
    if len(base) > reader["input_tokens"]:
        raise ValueError("Question exceeds UnifiedQA input limit")
    context, ids, trace, context_tokens = "", base, [], 0
    for index, score in ranking:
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
            break
        context, ids, context_tokens = candidate, proposed, length
        trace.append({"id": node["id"], "layer": node["layer"], "score": float(score)})
    return ids, trace, context_tokens


def rank(nodes, vectors, query, condition):
    indices = (
        list(range(len(nodes)))
        if condition == "D"
        else [i for i, node in enumerate(nodes) if node["layer"] == 0]
    )
    candidates = vectors[indices]
    scores = (
        candidates
        @ query
        / np.maximum(np.linalg.norm(candidates, axis=1) * np.linalg.norm(query), 1e-12)
    )
    return sorted(
        zip(indices, scores, strict=True),
        key=lambda item: (-item[1], nodes[item[0]]["id"]),
    )


def main():
    deadline = time.monotonic() + 1350
    matches = [
        path
        for path in Path("/kaggle/input").rglob("test_export.json")
        if sha(path) == EXPORT_SHA256
    ]
    if len(matches) != 1:
        raise ValueError(f"Expected one frozen export, found {len(matches)}")
    export_path = matches[0]
    export = json.loads(export_path.read_text(encoding="utf-8"))
    folder = export_path.parent
    config = yaml.safe_load(checked(folder / "final.yaml", export["config_sha256"]).read_bytes())
    reader = config["reader"]
    if (
        export["dataset"] not in ("qasper", "narrativeqa")
        or export["cohort"] not in (f"{export['dataset']}/pilot", f"{export['dataset']}/report")
        or export["tree_seed"] != 42
        or config["dataset"]["name"] != export["dataset"]
        or config["dataset"]["manifest_sha256"] != export["frozen_manifest_sha256"]
        or reader["dtype"] != "float32"
        or reader["context_tokens"] != 400
        or reader["input_tokens"] != 512
        or not torch.cuda.is_available()
    ):
        raise ValueError("Unexpected paper benchmark reader or export")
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
    if {p.dtype for p in model.parameters()} != {torch.float32}:
        raise ValueError("Reader is not FP32")
    skipped = set(SKIP_QUESTIONS)
    all_questions = {
        q["id"]
        for item in export["documents"]
        for q in json.loads(
            checked(folder / f"{item['id']}-tree.json", item["sha256"]).read_text(encoding="utf-8")
        )["questions"]
    }
    if not skipped <= all_questions:
        raise ValueError("Unknown resume question IDs")
    provenance = {
        field: export[field]
        for field in ("dataset", "cohort", "tree_seed", "batch", "config_sha256", "run_sha256")
    }
    provenance.update(
        reader=reader["model"],
        reader_revision=reader["revision"],
        reader_device="cuda:0",
        dtype="float32",
        input_sha256=EXPORT_SHA256,
    )
    output = Path("/kaggle/working")
    written = 0
    with (output / "paper_predictions.jsonl").open("w", encoding="utf-8") as stream:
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
                if question["id"] in skipped:
                    continue
                if time.monotonic() >= deadline:
                    break
                if question["options"]:
                    raise ValueError(f"Unexpected options for {question['id']}")
                for condition in "CD":
                    started = time.perf_counter()
                    ranking = rank(nodes, vectors, query, condition)
                    ids, trace, context_tokens = pack(
                        tokenizer, question["question"], nodes, ranking, reader
                    )
                    tokens = torch.tensor([ids], device="cuda:0")
                    mask = torch.ones_like(tokens)
                    with torch.inference_mode():
                        generated = model.generate(
                            input_ids=tokens,
                            attention_mask=mask,
                            max_new_tokens=reader["max_new_tokens"],
                            do_sample=False,
                        )
                    answer = tokenizer.decode(generated[0], skip_special_tokens=True)
                    row = {
                        **provenance,
                        "article_id": article,
                        "question_id": question["id"],
                        "condition": condition,
                        "generated_text": answer,
                        "input_tokens": len(ids),
                        "context_tokens": context_tokens,
                        "output_tokens": len(generated[0]),
                        "selected_nodes": trace,
                        "reader_seconds": time.perf_counter() - started,
                    }
                    stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
                    stream.flush()
                written += 1
            if time.monotonic() >= deadline:
                break
    checks = {
        **provenance,
        "expected_questions": len(all_questions),
        "skipped_questions": len(skipped),
        "written_questions": written,
        "status": "complete" if written + len(skipped) == len(all_questions) else "soft_deadline",
    }
    (output / "paper_checks.json").write_text(json.dumps(checks, indent=2), encoding="utf-8")
    print(json.dumps(checks), flush=True)


if __name__ == "__main__":
    main()
