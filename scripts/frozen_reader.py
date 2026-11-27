"""Run the four fixed QuALITY retrieval conditions with UnifiedQA-3B in FP32."""

import hashlib
import importlib.util
import json
import os
import re
import subprocess
import sys
import time
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

os.environ.setdefault("HF_HOME", "/tmp/raptor-hf")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import torch
import yaml

missing = [
    pkg
    for module, pkg in (
        ("rank_bm25", "rank-bm25==0.2.2"),
        ("sentencepiece", "sentencepiece==0.2.1"),
    )
    if importlib.util.find_spec(module) is None
]
if (
    importlib.util.find_spec("google") is None
    or importlib.util.find_spec("google.protobuf") is None
):
    missing.append("protobuf>=5,<7")
if missing:
    subprocess.run([sys.executable, "-m", "pip", "-q", "install", *missing], check=True)

from rank_bm25 import BM25Okapi  # noqa: E402
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer  # noqa: E402
from transformers import __version__ as transformers_version  # noqa: E402

CONDITIONS = {
    "A": "question_only",
    "B": "bm25_leaves",
    "C": "sbert_leaves",
    "D": "raptor_all_layers",
}
SEPARATOR = r" \n "


def checked_path(path, expected):
    with path.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual != expected:
        raise ValueError(f"SHA-256 mismatch for {path.name}")
    return path


def words(value):
    return re.findall(r"\w+", unicodedata.normalize("NFKC", value).casefold())


def text_input(record, context=""):
    options = " ".join(
        f"({label}) {answer}" for label, answer in zip("abcd", record["options"], strict=True)
    )
    return SEPARATOR.join([record["question"], options] + ([context] if context else [])).lower()


def rank_nodes(condition, nodes, vectors, query, question, leaf_indices, lexical):
    if condition == "A":
        return []
    indices = range(len(nodes)) if condition == "D" else leaf_indices
    if condition == "B":
        scores = lexical.get_scores(words(question))
    else:
        candidate_vectors = vectors[list(indices)]
        scores = (
            candidate_vectors
            @ query
            / np.maximum(np.linalg.norm(candidate_vectors, axis=1) * np.linalg.norm(query), 1e-12)
        )
    return sorted(
        zip(indices, scores, strict=True),
        key=lambda pair: (-pair[1], nodes[pair[0]]["id"]),
    )


def pack(tokenizer, record, nodes, ranking, reader):
    base = tokenizer(text_input(record), truncation=False)["input_ids"]
    if len(base) > reader["input_tokens"]:
        raise ValueError(f"Question and options exceed the reader limit for {record['id']}")
    rendered = []
    trace = []
    ids = base
    used_context_tokens = 0
    for index, score in ranking:
        node = nodes[index]
        proposed = [*rendered, node["text"]]
        context = "\n\n".join(proposed)
        candidate = tokenizer(text_input(record, context), truncation=False, verbose=False)[
            "input_ids"
        ]
        context_count = len(
            tokenizer(context.lower(), add_special_tokens=False, truncation=False)["input_ids"]
        )
        if len(candidate) > reader["input_tokens"] or context_count > reader["context_tokens"]:
            break
        ids = candidate
        used_context_tokens = context_count
        rendered = proposed
        trace.append({"id": node["id"], "layer": node["layer"], "score": float(score)})
    return ids, trace, used_context_tokens


def map_text(output, options):
    label = re.fullmatch(r"(?:\(\s*([a-d])\s*\)|([a-d]))[.!]?", output.strip(), re.IGNORECASE)
    if label:
        return (label[1] or label[2]).upper(), "generated_label"
    matches = [
        key for key, choice in zip("ABCD", options, strict=True) if words(choice) == words(output)
    ]
    if len(matches) == 1:
        return matches[0], "normalized_option_text"
    return None, None


def read_answer(model, tokenizer, ids, options, reader):
    assert len(ids) <= reader["input_tokens"]
    tokens = torch.tensor([ids], device="cuda:0")
    mask = torch.ones_like(tokens)
    with torch.inference_mode():
        encoded = model.get_encoder()(input_ids=tokens, attention_mask=mask, return_dict=True)
        generated = model.generate(
            encoder_outputs=encoded,
            attention_mask=mask,
            max_new_tokens=reader["max_new_tokens"],
            do_sample=False,
            return_dict_in_generate=True,
            output_scores=True,
        )
        output = generated.sequences
        token_scores = model.compute_transition_scores(
            output, generated.scores, normalize_logits=True
        )
        confidence = float(token_scores.mean())
        if not np.isfinite(confidence):
            raise ValueError("Nonfinite generated answer score")
        raw = tokenizer.decode(output[0], skip_special_tokens=True)
        stopped = bool((output[0] == model.generation_config.eos_token_id).any().item())
        choice, mapping = map_text(raw, options)
        scores = None
        if choice is None or not stopped:
            scores = {}
            for label, option in zip("ABCD", options, strict=True):
                labels = tokenizer(option.lower(), return_tensors="pt", truncation=False)[
                    "input_ids"
                ].to("cuda:0")
                value = model(
                    encoder_outputs=encoded,
                    attention_mask=mask,
                    labels=labels,
                    use_cache=False,
                )
                scores[label] = -float(value.loss)
            if not all(np.isfinite(value) for value in scores.values()):
                raise ValueError("Nonfinite UnifiedQA option score")
            choice = max(scores, key=scores.get)
            mapping = "option_mean_token_log_likelihood"
    return raw, stopped, choice, mapping, scores, confidence


def main():
    manifests = sorted(Path("/kaggle/input").rglob("validation_export.json"))
    if len(manifests) != 1:
        raise ValueError(f"Expected one exported validation manifest, found {len(manifests)}")
    manifest = json.loads(manifests[0].read_text(encoding="utf-8"))
    root = manifests[0].parent
    config_sha256 = manifest["config_sha256"]
    config = yaml.safe_load(checked_path(root / "final.yaml", config_sha256).read_bytes())
    dataset = config["dataset"]
    reader = config["reader"]
    if (
        manifest["cohort"] != f"{dataset['name']}/{dataset['cohort']}"
        or manifest["frozen_manifest_sha256"] != dataset["manifest_sha256"]
        or config["conditions"] != CONDITIONS
        or reader["dtype"] != "float32"
    ):
        raise ValueError("Wrong frozen validation contract")
    documents = []
    for item in manifest["documents"]:
        article = item["id"]
        doc = json.loads(
            checked_path(root / f"{article}-tree.json", item["sha256"]).read_text(encoding="utf-8")
        )
        arrays = {
            name: np.load(checked_path(root / name, sha), allow_pickle=False)
            for name, sha in doc["files"].items()
        }
        vectors = arrays[f"{article}-nodes.npy"]
        queries = arrays[f"{article}-queries.npy"]
        if (
            doc["id"] != article
            or len(doc["questions"]) != item["questions"]
            or doc["config_sha256"] != config_sha256
        ):
            raise ValueError(f"Question manifest mismatch for {article}")
        width = config["embedding"]["dimensions"]
        if vectors.shape != (len(doc["nodes"]), width) or queries.shape != (
            len(doc["questions"]),
            width,
        ):
            raise ValueError(f"Wrong export dimensions for {article}")
        if any(
            array.dtype != np.float32 or not np.isfinite(array).all() for array in arrays.values()
        ):
            raise ValueError(f"Invalid exported FP32 embeddings for {article}")
        documents.append((doc, vectors, queries))
    if not torch.cuda.is_available():
        raise RuntimeError("The frozen FP32 reader requires a Kaggle GPU")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    model_started = time.perf_counter()
    print(
        f"GPU={torch.cuda.get_device_name(0)} torch={torch.__version__} loading {reader}",
        flush=True,
    )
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
        raise ValueError("UnifiedQA parameters are not uniformly FP32")
    if {str(parameter.device) for parameter in model.parameters()} != {"cuda:0"}:
        raise ValueError("UnifiedQA parameters did not all load on GPU 0")
    torch.cuda.synchronize()
    model_load = time.perf_counter() - model_started
    print(f"Model ready in {model_load:.2f}s. Loaded FP32 weights.", flush=True)
    counts = Counter()
    stats = defaultdict(lambda: {"reader_seconds": 0.0, "retrieval_seconds": 0.0, "rows": 0})
    maximum = 0
    output_root = Path("/kaggle/working")
    with (output_root / "predictions.jsonl").open("w", encoding="utf-8") as stream:
        for doc, vectors, queries in documents:
            nodes = doc["nodes"]
            leaves = [i for i, node in enumerate(nodes) if node["layer"] == 0]
            lexical = BM25Okapi([words(nodes[i]["text"]) or [""] for i in leaves])
            for question, query in zip(doc["questions"], queries, strict=True):
                for condition, name in CONDITIONS.items():
                    started = time.perf_counter()
                    ranking = rank_nodes(
                        condition,
                        nodes,
                        vectors,
                        query,
                        question["question"],
                        leaves,
                        lexical,
                    )
                    ids, trace, context_tokens = pack(tokenizer, question, nodes, ranking, reader)
                    retrieval_seconds = time.perf_counter() - started
                    torch.cuda.synchronize()
                    started = time.perf_counter()
                    raw, stopped, choice, mapping, scores, confidence = read_answer(
                        model,
                        tokenizer,
                        ids,
                        question["options"],
                        reader,
                    )
                    torch.cuda.synchronize()
                    reader_seconds = time.perf_counter() - started
                    if choice not in "ABCD" or len(choice) != 1:
                        raise ValueError("Reader answer failed to map to an option")
                    row = {
                        "config_sha256": config_sha256,
                        "cohort": manifest["cohort"],
                        "article_id": doc["id"],
                        "question_id": question["id"],
                        "condition": condition,
                        "retrieval": name,
                        "input_tokens": len(ids),
                        "context_tokens": context_tokens,
                        "generated_mean_log_probability": confidence,
                        "top_retrieval": [
                            {
                                "id": nodes[index]["id"],
                                "layer": nodes[index]["layer"],
                                "score": float(score),
                            }
                            for index, score in ranking[:5]
                        ],
                        "selected_nodes": trace,
                        "generated_text": raw,
                        "generated_eos": stopped,
                        "mapped_option": choice,
                        "mapping_method": mapping,
                        "option_scores": scores,
                        "retrieval_seconds": retrieval_seconds,
                        "reader_seconds": reader_seconds,
                    }
                    stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
                    stream.flush()
                    maximum = max(maximum, len(ids))
                    counts[mapping] += 1
                    aggregate = stats[doc["id"]]
                    aggregate["reader_seconds"] += reader_seconds
                    aggregate["retrieval_seconds"] += retrieval_seconds
                    aggregate["rows"] += 1
                print(
                    f"Article {doc['id']} completed {stats[doc['id']]['rows']} predictions",
                    flush=True,
                )
    expected = sum(item["questions"] for item in manifest["documents"]) * len(CONDITIONS)
    if sum(counts.values()) != expected:
        raise ValueError("Incomplete prediction grid")
    metrics = {
        "config_sha256": config_sha256,
        "frozen_manifest_sha256": manifest["frozen_manifest_sha256"],
        "reader": reader,
        "dtype": "float32",
        "gpu": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "transformers": transformers_version,
        "tokenizer": type(tokenizer).__name__,
        "peak_gpu_allocated_bytes": torch.cuda.max_memory_allocated(0),
        "model_load_seconds": model_load,
        "maximum_input_tokens": maximum,
        "context_cap_tokens": reader["context_tokens"],
        "predictions": expected,
        "mapping_methods": dict(counts),
        "document_times": dict(stats),
        "conditions": CONDITIONS,
    }
    (output_root / "kaggle_metrics.json").write_text(
        json.dumps(metrics, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(metrics), flush=True)


if __name__ == "__main__":
    main()
