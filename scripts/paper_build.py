"""Build QASPER/NarrativeQA trees in resumable manifest-bound batches."""

import argparse
import hashlib
import math
import re
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from copy import deepcopy
from pathlib import Path
from threading import Lock

import numpy as np
import yaml
from dotenv import load_dotenv
from fast_chunks import export_leaves

from raptor_bench.config import Limits, ProviderConfig, TreeConfig
from raptor_bench.indexing import SBERTEncoder, Tokenizer, build_tree
from raptor_bench.io import read_json, write_json
from raptor_bench.paper_datasets import load_paper_cohort
from raptor_bench.providers import Budget, Gateway, ProviderFailure

RATES = {"prompt_tokens": 0.15, "completion_tokens": 0.50}
PREVIOUS_WRITER_SHA256 = {
    "5ae2a064b67e12b31e93b2a73f50a3a01977094dcac394ae549ea72314b58c4f",
    "4e9e6d4b3301029ad362a219ff695497f7c3d3baf1b25d1bb926d430e568ce97",
    "c92e468c374da3d999c7c3e57dff2ad8b254cbd9bf888b91640d28d8bca55ba9",
}


def trim_to_embeddable_sentence(text: str, can_embed) -> str | None:
    """Keep the longest complete sentence prefix that fits the embedding model."""
    matches = list(re.finditer(r"""[.!?]["'’”)\]]*(?=\s|$)""", text))
    for match in reversed(matches):
        complete = text[: match.end()].strip()
        if complete != text.strip() and can_embed(complete):
            return complete
    return None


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


def build_document(
    article, examples, leaves, queries, target, gateway, encoder, tokenizer, config, provenance
):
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
        trimmed_candidates = []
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
                out = gateway.complete(messages, purpose=f"paper-summary:{article}")
            except ProviderFailure as error:
                if error.status != 200:
                    raise
                continue
            text = out["content"].strip()
            if re.search(r"[.!?][\"'’”)\]]*$", text) and encoder.can_embed(text):
                tokens = tokenizer.count(text)
                candidates.append((abs(tokens - target_tokens), out, text, False))
                if (
                    tokens <= max(6, math.ceil(target_tokens * prompt["retry_over_target_ratio"]))
                    or len(candidates) == 2
                ):
                    break
            else:
                complete = trim_to_embeddable_sentence(text, encoder.can_embed)
                if complete and tokenizer.count(complete) >= prompt["minimum_target_tokens"]:
                    trimmed_candidates.append(
                        (abs(tokenizer.count(complete) - target_tokens), out, complete, True)
                    )
        if not candidates:
            candidates = trimmed_candidates
        if not candidates:
            raise ValueError(f"No complete embeddable summary for article {article}")
        _, out, text, tail_trimmed = min(candidates, key=lambda candidate: candidate[0])
        responses.append(
            {
                "finish_reason": out["finish_reason"],
                "response_id": out["response_id"],
                "model": out["model"],
                "usage": out["usage"],
                "seconds": out["seconds"],
                "cache_hit": out["cache_hit"],
                "target_tokens": target_tokens,
                "tail_trimmed": tail_trimmed,
            }
        )
        return text

    if max(tokenizer.count(node.text) for node in leaves) > config_tree.chunk_tokens:
        raise ValueError(f"Chunking exceeded 100 tokens for {article}")
    nodes, events = build_tree(
        leaves, encoder, tokenizer, config_tree, summarize, provenance["tree_seed"]
    )
    lengths = {node.id: tokenizer.count(node.text) for node in nodes}
    parents = [node for node in nodes if node.layer]
    summary_rows = []
    for node, response in zip(parents, responses, strict=True):
        child_tokens = sum(lengths[child] for child in node.children)
        summary_rows.append(
            {
                **provenance,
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
    save_array(queries_path, queries)
    tree_path = target / f"{article}-tree.json"
    write_json(
        tree_path,
        {
            "id": article,
            "title": examples[0].sources[0].title,
            "nodes": records,
            **provenance,
            "questions": questions,
            "files": {path.name: hash_file(path) for path in (vectors_path, queries_path)},
        },
    )
    stats = {
        **provenance,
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
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--dataset", choices=("qasper", "narrativeqa"), required=True)
    parser.add_argument("--role", choices=("pilot", "report"), required=True)
    parser.add_argument("--batch", type=int, required=True)
    parser.add_argument("--batch-size", type=int, required=True)
    parser.add_argument("--max-calls", type=int)
    parser.add_argument("--max-input-tokens", type=int)
    parser.add_argument("--max-output-tokens", type=int)
    args = parser.parse_args()
    repo = args.repo.resolve()
    output = args.out.resolve()
    load_dotenv(repo / ".env", override=False)
    if args.workers < 1 or args.batch < 1 or args.batch_size < 1:
        parser.error("workers, batch and batch-size must be positive")
    base_path = repo / "config/final.yaml"
    base_bytes = base_path.read_bytes()
    paper_manifest = repo / "data/paper_benchmarks_manifest.json"
    paper_manifest_sha = hash_file(paper_manifest)
    frozen = read_json(paper_manifest)
    if frozen["benchmark_config"]["sha256"] != hashlib.sha256(base_bytes).hexdigest():
        raise ValueError("The frozen RAPTOR parameter reference changed")
    config = deepcopy(yaml.safe_load(base_bytes))
    config["dataset"] = {
        "name": args.dataset,
        "cohort": args.role,
        "manifest": "data/paper_benchmarks_manifest.json",
        "manifest_sha256": paper_manifest_sha,
    }
    config_bytes = yaml.safe_dump(config, sort_keys=False, allow_unicode=True).encode("utf-8")
    config_sha256 = hashlib.sha256(config_bytes).hexdigest()
    overrides = {
        key: value
        for key, value in {
            "max_calls": args.max_calls,
            "max_input_tokens": args.max_input_tokens,
            "max_output_tokens": args.max_output_tokens,
        }.items()
        if value is not None
    }
    if overrides:
        config["execution"]["per_article_limits"].update(overrides)
    seed = config["seed"]
    provenance = {
        "config_sha256": config_sha256,
        "tree_seed": seed,
        "dataset": args.dataset,
        "batch": args.batch,
        "source_adapter_sha256": hash_file(repo / "src/raptor_bench/paper_datasets.py"),
        "run_sha256": hashlib.sha256(
            f"{config_sha256}:{args.dataset}/{args.role}:{seed}".encode()
        ).hexdigest(),
    }
    if overrides:
        provenance["operational_limits"] = config["execution"]["per_article_limits"]
    summary = ProviderConfig.model_validate(config["summarizer"])
    limits = Limits.model_validate(config["execution"]["per_article_limits"])
    tokenizer = Tokenizer()
    if seed not in frozen["tree_seeds_planned"]:
        raise ValueError("Tree seed differs from frozen paper benchmark selection")
    manifest_articles = frozen["datasets"][args.dataset]["selection"][args.role]["articles"]
    articles = [item["article_id"] for item in manifest_articles][
        (args.batch - 1) * args.batch_size : args.batch * args.batch_size
    ]
    if not articles:
        raise ValueError("Requested an empty paper benchmark batch")
    examples, source_diagnostics = load_paper_cohort(
        repo, args.dataset, args.role, paper_manifest_sha, set(articles)
    )
    groups = defaultdict(list)
    for example in examples:
        groups[example.group].append(example)
    if set(groups) != set(articles):
        raise ValueError("Loaded articles do not match manifest")
    target = output / "kaggle-input"
    target.mkdir(parents=True, exist_ok=True)
    contract = {
        **provenance,
        "fast_chunks_sha256": hash_file(Path(__file__).with_name("fast_chunks.py")),
        "frozen_manifest_sha256": paper_manifest_sha,
        "cohort": f"{args.dataset}/{args.role}",
        "article_ids": articles,
        "writer_sha256": hash_file(Path(__file__)),
        "usd_per_million_tokens": RATES,
    }
    if overrides:
        contract["operational_limits"] = config["execution"]["per_article_limits"]
    contract_path = output / "local_contract.json"
    if contract_path.exists():
        existing_contract = read_json(contract_path)
        old_writer = existing_contract["writer_sha256"]
        if old_writer in PREVIOUS_WRITER_SHA256:
            existing_contract["writer_sha256"] = contract["writer_sha256"]
        if overrides and "operational_limits" not in existing_contract:
            existing_contract["operational_limits"] = contract["operational_limits"]
        if existing_contract != contract:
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
        import torch

        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        encoder = SharedEncoder(config["embedding"])

        def process(article):
            state = output / "summaries" / article
            (source,) = groups[article][0].sources
            leaves = export_leaves(source, encoder, tokenizer, config["tree"]["chunk_tokens"])
            queries = encoder.encode([example.question for example in groups[article]])
            gateway = Gateway(
                summary,
                state / "cache",
                Budget(state / "budget.json", limits),
                tokenizer,
                state / "summary_api.jsonl",
                config_sha256=config_sha256,
            )
            gateway.event_provenance.update(provenance)
            try:
                print(
                    f"{article}: building local tree for {len(groups[article])} questions",
                    flush=True,
                )
                result = build_document(
                    article,
                    groups[article],
                    leaves,
                    queries,
                    target,
                    gateway,
                    encoder,
                    tokenizer,
                    config,
                    provenance,
                )
                result["source_diagnostics"] = source_diagnostics[article]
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
        **provenance,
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
    write_json(
        output / "local_metrics.json",
        {
            **provenance,
            "documents": [stats[article] for article in articles],
        },
    )
    write_json(target / "test_export.json", package)
    print(
        f"Exported {args.dataset} batch {args.batch}: {len(articles)} trees; "
        f"config {config_sha256}",
        flush=True,
    )


if __name__ == "__main__":
    main()
