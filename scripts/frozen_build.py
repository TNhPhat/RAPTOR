"""Export every manifest-selected QuALITY validation article for the frozen reader."""

import argparse
import hashlib
import math
import re
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from threading import Lock

import numpy as np
import torch
import yaml
from dotenv import load_dotenv

from raptor_bench.config import Limits, ProviderConfig, TreeConfig
from raptor_bench.frozen import load_cohort
from raptor_bench.indexing import SBERTEncoder, Tokenizer, build_tree, make_leaves
from raptor_bench.io import read_json, write_json
from raptor_bench.providers import Budget, Gateway, ProviderFailure

RATES = {"prompt_tokens": 0.15, "completion_tokens": 0.50}


class SharedEncoder:
    def __init__(self, fields):
        self.encoder = SBERTEncoder(fields["model"], fields["revision"], fields["device"])
        self.lock = Lock()

    def encode(self, texts):
        with self.lock:
            return self.encoder.encode(texts)

    def can_embed(self, text):
        model = self.encoder.model
        with self.lock:
            return len(model.tokenizer.encode(text)) <= model.max_seq_length


def hash_file(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save_array(path, array):
    staged = path.with_suffix(".tmp")
    with staged.open("wb") as stream:
        np.save(stream, np.asarray(array, dtype=np.float32), allow_pickle=False)
    staged.replace(path)


def build_document(article, examples, target, gateway, encoder, tokenizer, config, config_sha256):
    started = time.perf_counter()
    responses = []
    config_tree = TreeConfig.model_validate(config["tree"])
    prompt = config["summary_prompt"]

    def summarize(context):
        target_tokens = min(
            prompt["maximum_target_tokens"],
            max(
                prompt["minimum_target_tokens"],
                round(tokenizer.count(context) * prompt["target_ratio"]),
            ),
        )
        word_limit = max(prompt["minimum_words"], round(target_tokens / prompt["tokens_per_word"]))
        candidates = []
        limits = dict.fromkeys(
            max(
                prompt["minimum_words"],
                math.floor(word_limit * prompt["retry_word_ratio"] ** step),
            )
            for step in range(3)
        )
        for limit in limits:
            messages = [
                {"role": "system", "content": prompt["system"]},
                {
                    "role": "user",
                    "content": prompt["user"].format(limit=limit) + "\n\n" + context,
                },
            ]
            try:
                out = gateway.complete(messages, purpose=f"validation-summary:{article}")
            except ProviderFailure as error:
                if error.status != 200:
                    raise
                continue
            text = out["content"].strip()
            if re.search(r"[.!?][\"'’”)\]]*$", text) and encoder.can_embed(text):
                tokens = tokenizer.count(text)
                candidates.append((abs(tokens - target_tokens), out, text))
                if (
                    tokens <= max(6, math.ceil(target_tokens * prompt["retry_over_target_ratio"]))
                    or len(candidates) == 2
                ):
                    break
        if not candidates:
            raise ValueError(f"No complete embeddable summary for article {article}")
        _, out, text = min(candidates, key=lambda candidate: candidate[0])
        responses.append(
            {
                "finish_reason": out["finish_reason"],
                "response_id": out["response_id"],
                "model": out["model"],
                "usage": out["usage"],
                "seconds": out["seconds"],
                "cache_hit": out["cache_hit"],
                "target_tokens": target_tokens,
            }
        )
        return text

    leaves = make_leaves(examples[0].sources, encoder, tokenizer, config_tree.chunk_tokens)
    if max(tokenizer.count(node.text) for node in leaves) > config_tree.chunk_tokens:
        raise ValueError(f"Chunking exceeded 100 tokens for {article}")
    nodes, events = build_tree(leaves, encoder, tokenizer, config_tree, summarize, config["seed"])
    lengths = {node.id: tokenizer.count(node.text) for node in nodes}
    parents = [node for node in nodes if node.layer]
    summary_rows = []
    for node, response in zip(parents, responses, strict=True):
        child_tokens = sum(lengths[child] for child in node.children)
        summary_rows.append(
            {
                "config_sha256": config_sha256,
                **response,
                "node_id": node.id,
                "layer": node.layer,
                "summary_tokens": lengths[node.id],
                "child_tokens": child_tokens,
                "rho": lengths[node.id] / child_tokens,
            }
        )
    usage_known = all(row["usage"] for row in summary_rows)
    usage = {k: sum(row["usage"][k] for row in summary_rows if row["usage"]) for k in RATES}
    questions = [{"id": e.id, "question": e.question, "options": e.options} for e in examples]
    records = []
    for node in nodes:
        value = node.to_dict()
        value.pop("embedding")
        records.append(value)
    vectors_path = target / f"{article}-nodes.npy"
    queries_path = target / f"{article}-queries.npy"
    save_array(vectors_path, [node.embedding for node in nodes])
    save_array(queries_path, encoder.encode([e.question for e in examples]))
    tree_path = target / f"{article}-tree.json"
    write_json(
        tree_path,
        {
            "id": article,
            "title": examples[0].sources[0].title,
            "nodes": records,
            "config_sha256": config_sha256,
            "questions": questions,
            "files": {path.name: hash_file(path) for path in (vectors_path, queries_path)},
        },
    )
    stats = {
        "config_sha256": config_sha256,
        "id": article,
        "questions": len(examples),
        "source_tokens": tokenizer.count(examples[0].sources[0].text),
        "node_counts_by_layer": dict(sorted(Counter(node.layer for node in nodes).items())),
        "layers_including_leaves": len({node.layer for node in nodes}),
        "maximum_leaf_tokens": max(lengths[node.id] for node in leaves),
        "tree_events": events,
        "summary_checks": summary_rows,
        "mean_rho": float(np.mean([row["rho"] for row in summary_rows])) if summary_rows else None,
        "weighted_rho": (
            sum(row["summary_tokens"] for row in summary_rows)
            / sum(row["child_tokens"] for row in summary_rows)
        )
        if summary_rows
        else None,
        "provider_usage_complete": usage_known,
        "provider_usage": usage,
        "catalog_cost_estimate_usd": (
            sum(usage[k] * RATES[k] for k in RATES) / 1_000_000 if usage_known else None
        ),
        "build_seconds": time.perf_counter() - started,
        "tree_sha256": hash_file(tree_path),
    }
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    repo = args.repo.resolve()
    output = args.out.resolve()
    load_dotenv(repo / ".env", override=False)
    if args.workers < 1:
        parser.error("--workers must be at least 1")
    config_path = repo / "config/final.yaml"
    config_bytes = config_path.read_bytes()
    config_sha256 = hashlib.sha256(config_bytes).hexdigest()
    config = yaml.safe_load(config_bytes)
    summary = ProviderConfig.model_validate(config["summarizer"])
    limits = Limits.model_validate(config["execution"]["per_article_limits"])
    tokenizer = Tokenizer()
    dataset = config["dataset"]
    manifest_path = repo / dataset["manifest"]
    if hash_file(manifest_path) != dataset["manifest_sha256"]:
        raise ValueError("Frozen manifest SHA-256 mismatch")
    manifest = read_json(manifest_path)
    if manifest["seed"] != config["seed"]:
        raise ValueError("Seed mismatch with the frozen cohort")
    examples = load_cohort(manifest_path, manifest, dataset["name"], dataset["cohort"])
    groups = defaultdict(list)
    for example in examples:
        groups[example.group].append(example)
    articles = list(groups)
    target = output / "kaggle-input"
    target.mkdir(parents=True, exist_ok=True)
    contract = {
        "config_sha256": config_sha256,
        "frozen_manifest_sha256": dataset["manifest_sha256"],
        "cohort": f"{dataset['name']}/{dataset['cohort']}",
        "article_ids": articles,
        "writer_sha256": hash_file(Path(__file__)),
        "usd_per_million_tokens": RATES,
    }
    contract_path = output / "local_contract.json"
    if contract_path.exists() and read_json(contract_path) != contract:
        raise ValueError("Use a new output directory for a changed validation contract")
    write_json(contract_path, contract)
    stats = {}
    pending = []
    for article in articles:
        path = output / f"{article}-stats.json"
        if path.exists():
            result = read_json(path)
            tree_path = target / f"{article}-tree.json"
            if hash_file(tree_path) != result["tree_sha256"] or any(
                hash_file(target / name) != checksum
                for name, checksum in read_json(tree_path)["files"].items()
            ):
                raise ValueError(f"Completed export for {article} has changed")
            stats[article] = result
            print(f"{article}: verified tree reused", flush=True)
        else:
            pending.append(article)
    if pending:
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        encoder = SharedEncoder(config["embedding"])

        def process(article):
            state = output / "summaries" / article
            gateway = Gateway(
                summary,
                state / "cache",
                Budget(state / "budget.json", limits),
                tokenizer,
                state / "summary_api.jsonl",
                config_sha256=config_sha256,
            )
            try:
                print(
                    f"{article}: building local tree for {len(groups[article])} questions",
                    flush=True,
                )
                result = build_document(
                    article,
                    groups[article],
                    target,
                    gateway,
                    encoder,
                    tokenizer,
                    config,
                    config_sha256,
                )
                write_json(output / f"{article}-stats.json", result)
                print(
                    f"{article}: rho={result['mean_rho']}, "
                    f"layers={result['layers_including_leaves']}",
                    flush=True,
                )
                return result
            finally:
                gateway.close()

        errors = []
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = {pool.submit(process, article): article for article in pending}
            for future in as_completed(futures):
                article = futures[future]
                try:
                    stats[article] = future.result()
                except Exception as error:
                    errors.append(article)
                    print(f"{article}: {type(error).__name__}: {error}", flush=True)
        if errors:
            raise RuntimeError(f"Incomplete article trees: {sorted(errors)}")
    package = {
        "frozen_manifest_sha256": contract["frozen_manifest_sha256"],
        "cohort": contract["cohort"],
        "config_sha256": config_sha256,
        "documents": [
            {
                "id": article,
                "sha256": stats[article]["tree_sha256"],
                "questions": stats[article]["questions"],
            }
            for article in articles
        ],
    }
    (target / "final.yaml").write_bytes(config_bytes)
    write_json(target / "validation_export.json", package)
    write_json(
        output / "local_metrics.json",
        {
            "config_sha256": config_sha256,
            "documents": [stats[article] for article in articles],
        },
    )
    print(
        f"Exported {len(articles)} trees and {len(examples)} questions with {config_sha256}",
        flush=True,
    )


if __name__ == "__main__":
    main()
