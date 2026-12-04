"""Run BM25 over existing LongBench leaves with frozen UnifiedQA FP32."""

import hashlib
import importlib.util
import json
import re
import subprocess
import sys
import time
import unicodedata
from pathlib import Path

import torch
import yaml

if importlib.util.find_spec("rank_bm25") is None:
    subprocess.run([sys.executable, "-m", "pip", "install", "rank-bm25==0.2.2"], check=True)

from rank_bm25 import BM25Okapi  # noqa: E402
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer  # noqa: E402

EXPORT_SHA256 = "EXPORT_SHA256_PLACEHOLDER"
SKIP_ARTICLES = ()


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def checked(path, expected):
    if sha(path) != expected:
        raise ValueError(f"Wrong SHA-256 for {path.name}")
    return path


def words(value):
    return re.findall(r"\w+", unicodedata.normalize("NFKC", value).casefold())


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


def main():
    deadline = time.monotonic() + 1350
    matches = [
        path
        for path in Path("/kaggle/input").rglob("test_export.json")
        if sha(path) == EXPORT_SHA256
    ]
    if len(matches) != 1:
        raise ValueError(f"Expected one exact frozen export, found {len(matches)}")
    export_path = matches[0]
    export = json.loads(export_path.read_text(encoding="utf-8"))
    folder = export_path.parent
    config = yaml.safe_load(checked(folder / "final.yaml", export["config_sha256"]).read_bytes())
    reader = config["reader"]
    if (
        export["dataset"] not in ("hotpotqa", "2wikimqa")
        or export["cohort"] != f"{export['dataset']}/report"
        or export["tree_seed"] != 42
        or reader["dtype"] != "float32"
        or reader["context_tokens"] != 400
        or reader["input_tokens"] != 512
        or config["dataset"]["manifest_sha256"] != export["frozen_manifest_sha256"]
        or not torch.cuda.is_available()
    ):
        raise ValueError("Unexpected frozen LongBench reader or export")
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
    skipped = set(SKIP_ARTICLES)
    expected = {doc["id"] for doc in export["documents"]}
    if not skipped <= expected:
        raise ValueError("Unknown resume IDs")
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
    with (output / "bm25_predictions.jsonl").open("w", encoding="utf-8") as stream:
        for item in export["documents"]:
            if item["id"] in skipped:
                continue
            if time.monotonic() >= deadline:
                break
            started = time.perf_counter()
            article = item["id"]
            tree = json.loads(checked(folder / f"{article}-tree.json", item["sha256"]).read_text())
            if tree["id"] != article or len(tree["questions"]) != 1:
                raise ValueError(f"Wrong tree/question count for {article}")
            question = tree["questions"][0]
            if question["options"]:
                raise ValueError(f"Unexpected options for {article}")
            leaves = [(i, node) for i, node in enumerate(tree["nodes"]) if node["layer"] == 0]
            if not leaves:
                raise ValueError(f"No leaves for {article}")
            bm25 = BM25Okapi([words(node["text"]) for _, node in leaves])
            scores = bm25.get_scores(words(question["question"]))
            ranking = sorted(
                ((index, score) for (index, _), score in zip(leaves, scores, strict=True)),
                key=lambda pair: (-pair[1], tree["nodes"][pair[0]]["id"]),
            )
            ids, trace, context_tokens = pack(
                tokenizer, question["question"], tree["nodes"], ranking, reader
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
                "condition": "B",
                "generated_text": answer,
                "input_tokens": len(ids),
                "context_tokens": context_tokens,
                "selected_nodes": trace,
                "reader_seconds": time.perf_counter() - started,
            }
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
            stream.flush()
            written += 1
    checks = {
        **provenance,
        "expected_questions": len(expected),
        "skipped_questions": len(skipped),
        "written_questions": written,
        "status": "complete" if written + len(skipped) == len(expected) else "soft_deadline",
    }
    (output / "bm25_checks.json").write_text(json.dumps(checks, indent=2), encoding="utf-8")
    print(json.dumps(checks), flush=True)


if __name__ == "__main__":
    main()
