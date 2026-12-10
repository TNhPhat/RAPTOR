"""Rerun only questions whose original top-ranked summary exceeded UnifiedQA's budget."""

import hashlib
import json
import time
from collections import defaultdict
from pathlib import Path


def checked(path, expected):
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"Wrong SHA-256 for {path.name}")
    return path


def pack(tokenizer, question, nodes, ranking, reader):
    base = tokenizer(question.lower(), truncation=False)["input_ids"]
    if len(base) > reader["input_tokens"]:
        raise ValueError("Question exceeds reader input limit")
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
    import numpy as np

    scores = (
        vectors @ query / np.maximum(np.linalg.norm(vectors, axis=1) * np.linalg.norm(query), 1e-12)
    )
    return sorted(enumerate(scores), key=lambda item: (-item[1], nodes[item[0]]["id"]))


MERGED_SHA256 = "MERGED_SHA256_PLACEHOLDER"
PATCH_SHA256 = "PATCH_SHA256_PLACEHOLDER"
DEVICE = "cuda:0"


def digest(blob):
    return hashlib.sha256(blob).hexdigest()


def one_file(name):
    matches = list(Path("/kaggle/input").rglob(name))
    if len(matches) != 1:
        raise ValueError(f"Expected exactly one {name}, found {len(matches)}")
    return matches[0]


def main():
    import numpy as np
    import torch
    import yaml
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    deadline = time.monotonic() + 10800
    export_path = one_file("merged_export.json")
    export = json.loads(checked(export_path, MERGED_SHA256).read_text(encoding="utf-8"))
    folder = export_path.parent
    config = yaml.safe_load(checked(folder / "final.yaml", export["config_sha256"]).read_bytes())
    reader = config["reader"]
    patch_path = one_file("patches.json")
    patch = json.loads(checked(patch_path, PATCH_SHA256).read_text(encoding="utf-8"))
    if (
        patch["dataset"] != export["dataset"]
        or patch["policy"] != "reader_facing_resummary_keep_original_embeddings"
        or patch["reader"] != reader["model"]
        or patch["reader_revision"] != reader["revision"]
        or export["variant"] != "skip_oversized_nodes_top_100"
        or export["tree_seed"] != 42
        or config["dataset"]["manifest_sha256"] != export["frozen_manifest_sha256"]
        or reader["dtype"] != "float32"
        or reader["context_tokens"] != 400
        or reader["input_tokens"] != 512
        or (DEVICE == "cuda:0" and not torch.cuda.is_available())
    ):
        raise ValueError("Reader, patch, or frozen export contract differs")
    by_article = defaultdict(dict)
    expected = {}
    for item in patch["patches"]:
        article, node_id = item["article_id"], item["node_id"]
        if node_id in by_article[article]:
            raise ValueError("Duplicate patched node")
        by_article[article][node_id] = item
        for qid in item["affected_question_ids"]:
            if qid in expected:
                raise ValueError("Duplicate affected question")
            expected[qid] = (article, node_id)
    if not expected:
        raise ValueError("No affected questions")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    tokenizer = AutoTokenizer.from_pretrained(reader["model"], revision=reader["revision"])
    model = AutoModelForSeq2SeqLM.from_pretrained(
        reader["model"],
        revision=reader["revision"],
        torch_dtype=torch.float32,
        device_map={"": 0 if DEVICE == "cuda:0" else "cpu"},
        low_cpu_mem_usage=True,
        weights_only=True,
    ).eval()
    if {parameter.dtype for parameter in model.parameters()} != {torch.float32}:
        raise ValueError("Reader is not FP32")
    provenance = {
        "dataset": export["dataset"],
        "cohort": export["cohort"],
        "tree_seed": export["tree_seed"],
        "config_sha256": export["config_sha256"],
        "merged_export_sha256": MERGED_SHA256,
        "patch_sha256": PATCH_SHA256,
        "packing_policy": "reader_facing_resummary_keep_original_embeddings",
        "reader": reader["model"],
        "reader_revision": reader["revision"],
        "reader_device": DEVICE,
        "dtype": "float32",
    }
    output = Path("/kaggle/working")
    written = set()
    with (output / "predictions-d-resummary.jsonl").open("w", encoding="utf-8") as stream:
        for item in export["documents"]:
            article = item["id"]
            if article not in by_article:
                continue
            tree = json.loads(
                checked(folder / f"{article}-tree.json", item["sha256"]).read_text(encoding="utf-8")
            )
            nodes = tree["nodes"]
            node_map = {node["id"]: node for node in nodes}
            for node_id, entry in by_article[article].items():
                if (
                    entry["source_tree_sha256"] != item["sha256"]
                    or digest(node_map[node_id]["text"].encode("utf-8")) != entry["original_sha256"]
                    or digest(entry["summary"].encode("utf-8")) != entry["summary_sha256"]
                    or node_map[node_id]["layer"] == 0
                ):
                    raise ValueError(f"Invalid patch source for {article}/{node_id}")
                summary = entry["summary"]
                count = len(tokenizer(summary.lower(), add_special_tokens=False)["input_ids"])
                if count != entry["summary_t5_tokens"] or count > 320:
                    raise ValueError(f"Patched node is too long: {article}/{node_id}")
                node_map[node_id]["text"] = summary
            arrays = {
                name: np.load(checked(folder / name, checksum), allow_pickle=False)
                for name, checksum in tree["files"].items()
            }
            vectors = arrays[f"{article}-nodes.npy"]
            queries = arrays[f"{article}-queries.npy"]
            if vectors.shape != (len(nodes), config["embedding"]["dimensions"]):
                raise ValueError("Node-vector shape mismatch")
            for question, query in zip(tree["questions"], queries, strict=True):
                qid = question["id"]
                if qid not in expected:
                    continue
                if expected[qid][0] != article or time.monotonic() >= deadline:
                    break
                started = time.perf_counter()
                ids, trace, rejected, context_tokens = pack(
                    tokenizer, question["question"], nodes, rank(nodes, vectors, query), reader
                )
                patch_node_id = expected[qid][1]
                if trace[0]["id"] != patch_node_id or len(ids) > 512:
                    raise ValueError(f"Patched top-1 node was not selected: {qid}")
                tokens = torch.tensor([ids], device=DEVICE)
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
                    "question_id": qid,
                    "condition": "D",
                    "patch_node_id": patch_node_id,
                    "patch_summary_sha256": by_article[article][patch_node_id]["summary_sha256"],
                    "generated_text": tokenizer.decode(generated[0], skip_special_tokens=True),
                    "input_tokens": len(ids),
                    "context_tokens": context_tokens,
                    "output_tokens": len(generated[0]),
                    "input_ids_sha256": digest(tokens.cpu().numpy().tobytes()),
                    "selected_nodes": trace,
                    "skipped_nodes": rejected,
                    "reader_seconds": time.perf_counter() - started,
                }
                stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
                stream.flush()
                written.add(qid)
            print(f"{article}: affected D answers checkpointed", flush=True)
            if time.monotonic() >= deadline:
                break
    checks = {
        **provenance,
        "expected_questions": len(expected),
        "written_questions": len(written),
        "status": "complete" if written == set(expected) else "soft_deadline",
    }
    (output / "checks-d-resummary.json").write_text(json.dumps(checks, indent=2), encoding="utf-8")
    print(json.dumps(checks), flush=True)


if __name__ == "__main__":
    main()
