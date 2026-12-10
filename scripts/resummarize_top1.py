"""Resummarize only skipped top-1 tree summaries with the frozen GLM provider."""

import argparse
import hashlib
import json
import re
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from zipfile import ZipFile

import yaml
from dotenv import load_dotenv
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from raptor_bench.config import Limits, ProviderConfig  # noqa: E402
from raptor_bench.indexing import Tokenizer  # noqa: E402
from raptor_bench.providers import Budget, Gateway, ProviderFailure  # noqa: E402

DATASETS = ("qasper", "narrativeqa", "hotpotqa", "2wikimqa")
WORD_LIMITS = (150, 120, 90, 70)
SENTENCE_END = re.compile(r"[.!?][\"'’”)\]]*$")


def sha(blob):
    return hashlib.sha256(blob).hexdigest()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    staged = path.with_suffix(path.suffix + ".tmp")
    staged.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    staged.replace(path)


def tasks_for_dataset(repo, dataset, tokenizer):
    root = repo / "runs/merged-skip-2026-12-07" / dataset
    checks = json.loads((root / "v1/checks-d-skip.json").read_text(encoding="utf-8"))
    rows = {}
    by_article = defaultdict(list)
    with (root / "v1/predictions-d-skip.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if row["question_id"] in rows:
                raise ValueError("Duplicate question in original reader log")
            rows[row["question_id"]] = row
            ranked = [(item["score"], item["id"], False) for item in row["selected_nodes"]]
            ranked += [(item["score"], item["id"], True) for item in row["skipped_nodes"]]
            top = min(ranked, key=lambda item: (-item[0], item[1]))
            if top[2]:
                by_article[row["article_id"]].append((row["question_id"], top[1]))
    if len(rows) != checks["written_questions"] or checks["status"] != "complete":
        raise ValueError("Reader log coverage differs from completion receipt")
    archive = root / f"raptor-paper-{dataset}-merged-trees.zip"
    tasks = {}
    with ZipFile(archive) as source:
        export_bytes = source.read("merged_export.json")
        if sha(export_bytes) != checks["merged_export_sha256"]:
            raise ValueError("Merged export hash differs from reader log")
        export = json.loads(export_bytes)
        source_hashes = {item["id"]: item["sha256"] for item in export["documents"]}
        for article, affected in by_article.items():
            tree_bytes = source.read(f"{article}-tree.json")
            if sha(tree_bytes) != source_hashes[article]:
                raise ValueError(f"Tree hash differs for {article}")
            tree = json.loads(tree_bytes)
            nodes = {node["id"]: node for node in tree["nodes"]}
            questions = {question["id"]: question["question"] for question in tree["questions"]}
            for qid, node_id in affected:
                key = (article, node_id)
                node = nodes[node_id]
                if node["layer"] == 0:
                    raise ValueError("Top-1 leaf unexpectedly skipped")
                task = tasks.setdefault(
                    key,
                    {
                        "dataset": dataset,
                        "article_id": article,
                        "node_id": node_id,
                        "layer": node["layer"],
                        "source_tree_sha256": source_hashes[article],
                        "original_sha256": sha(node["text"].encode("utf-8")),
                        "original_text": node["text"],
                        "questions": [],
                    },
                )
                task["questions"].append((qid, questions[qid]))
    for task in tasks.values():
        text = task["original_text"].lower()
        task["original_t5_tokens"] = len(
            tokenizer(text, add_special_tokens=False, truncation=False)["input_ids"]
        )
        if task["original_t5_tokens"] <= 400:
            raise ValueError("Skipped top-1 node does not exceed context budget")
    return tasks


def process_task(repo, run, config, tokenizer, task):
    dataset, article, node_id = task["dataset"], task["article_id"], task["node_id"]
    folder = run / "summaries" / dataset / article / node_id
    accepted = folder / "accepted.json"
    if accepted.exists():
        saved = json.loads(accepted.read_text(encoding="utf-8"))
        if saved["original_sha256"] != task["original_sha256"]:
            raise ValueError(f"Original node changed: {dataset}/{article}/{node_id}")
        summary = saved["summary"].lower()
        length = len(tokenizer(summary, add_special_tokens=False, truncation=False)["input_ids"])
        if length > 320 or not SENTENCE_END.search(saved["summary"]):
            raise ValueError("Cached summary exceeds budget or has an incomplete sentence")
        return saved, True
    folder.mkdir(parents=True, exist_ok=True)
    gateway = Gateway(
        ProviderConfig.model_validate(config["summarizer"]),
        folder / "cache",
        Budget(
            folder / "budget.json",
            Limits(max_calls=4, max_input_tokens=20000, max_output_tokens=3072),
        ),
        Tokenizer(),
        folder / "api_events.jsonl",
        config_sha256=sha((repo / "config/final.yaml").read_bytes()),
    )
    gateway.event_provenance.update({"dataset": dataset, "article_id": article, "node_id": node_id})
    attempts = []
    try:
        for word_limit in WORD_LIMITS:
            messages = [
                {"role": "system", "content": config["summary_prompt"]["system"]},
                {
                    "role": "user",
                    "content": (
                        f"Rewrite this existing cluster summary in at most {word_limit} words. "
                        "Preserve the most important names, numbers, events, and relations. "
                        "Use complete sentences. Output only the summary.\n\n"
                        + task["original_text"]
                    ),
                },
            ]
            answer = gateway.complete(
                messages, purpose=f"top1-resummary:{dataset}:{article}:{node_id}:{word_limit}"
            )
            summary = answer["content"].strip()
            tokens = len(
                tokenizer(summary.lower(), add_special_tokens=False, truncation=False)["input_ids"]
            )
            full_lengths = [
                len(
                    tokenizer(question.lower() + r" \n " + summary.lower(), truncation=False)[
                        "input_ids"
                    ]
                )
                for _, question in task["questions"]
            ]
            attempt = {
                "word_limit": word_limit,
                "t5_tokens": tokens,
                "max_full_input_tokens": max(full_lengths),
                "complete_sentence": bool(SENTENCE_END.search(summary)),
                "response_id": answer["response_id"],
                "usage": answer["usage"],
                "seconds": answer["seconds"],
                "cache_hit": answer["cache_hit"],
            }
            attempts.append(attempt)
            write_json(folder / "attempts.json", attempts)
            if tokens <= 320 and max(full_lengths) <= 512 and attempt["complete_sentence"]:
                saved = {
                    "dataset": dataset,
                    "article_id": article,
                    "node_id": node_id,
                    "layer": task["layer"],
                    "source_tree_sha256": task["source_tree_sha256"],
                    "original_sha256": task["original_sha256"],
                    "original_t5_tokens": task["original_t5_tokens"],
                    "summary": summary,
                    "summary_sha256": sha(summary.encode("utf-8")),
                    "summary_t5_tokens": tokens,
                    "max_full_input_tokens": max(full_lengths),
                    "affected_question_ids": sorted(qid for qid, _ in task["questions"]),
                    "provider": config["summarizer"]["model"],
                    "reader": config["reader"]["model"],
                    "reader_revision": config["reader"]["revision"],
                    "prompt_word_limit": word_limit,
                    "response_id": answer["response_id"],
                    "usage": answer["usage"],
                    "seconds": answer["seconds"],
                }
                write_json(accepted, saved)
                return saved, False
        # Some provider responses ignore the requested word limit. Keep the
        # longest complete-sentence prefix of the shortest cached response.
        candidates = []
        cached = {
            value["response_id"]: value
            for path in (folder / "cache").glob("*.json")
            if (value := json.loads(path.read_text(encoding="utf-8"))).get("response_id")
        }
        for attempt in attempts:
            response = cached.get(attempt["response_id"])
            if response is None:
                continue
            for match in re.finditer(r"[.!?][\"'’”)\]]*(?=\s|$)", response["content"]):
                prefix = response["content"][: match.end()].strip()
                tokens = len(
                    tokenizer(prefix.lower(), add_special_tokens=False, truncation=False)[
                        "input_ids"
                    ]
                )
                if tokens > 320:
                    continue
                full_lengths = [
                    len(
                        tokenizer(question.lower() + r" \n " + prefix.lower(), truncation=False)[
                            "input_ids"
                        ]
                    )
                    for _, question in task["questions"]
                ]
                if max(full_lengths) <= 512:
                    candidates.append((tokens, prefix, attempt, max(full_lengths)))
        if not candidates:
            raise ValueError("No complete summary within 320 T5 tokens")
        tokens, summary, attempt, full_input = max(candidates, key=lambda value: value[0])
        saved = {
            "dataset": dataset,
            "article_id": article,
            "node_id": node_id,
            "layer": task["layer"],
            "source_tree_sha256": task["source_tree_sha256"],
            "original_sha256": task["original_sha256"],
            "original_t5_tokens": task["original_t5_tokens"],
            "summary": summary,
            "summary_sha256": sha(summary.encode("utf-8")),
            "summary_t5_tokens": tokens,
            "max_full_input_tokens": full_input,
            "affected_question_ids": sorted(qid for qid, _ in task["questions"]),
            "provider": config["summarizer"]["model"],
            "reader": config["reader"]["model"],
            "reader_revision": config["reader"]["revision"],
            "prompt_word_limit": attempt["word_limit"],
            "response_id": attempt["response_id"],
            "usage": attempt["usage"],
            "seconds": attempt["seconds"],
            "sentence_prefix_trimmed": True,
        }
        write_json(accepted, saved)
        return saved, False
    finally:
        gateway.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--dataset", choices=DATASETS, required=True)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--inventory-only", action="store_true")
    args = parser.parse_args()
    repo = args.repo.resolve()
    load_dotenv(repo / ".env", override=False)
    config = yaml.safe_load((repo / "config/final.yaml").read_text(encoding="utf-8"))
    tokenizer = AutoTokenizer.from_pretrained(
        config["reader"]["model"], revision=config["reader"]["revision"], local_files_only=True
    )
    tasks = tasks_for_dataset(repo, args.dataset, tokenizer)
    run = repo / "runs/resummarized-top1-2026-12-07"
    inventory = [
        {k: v for k, v in task.items() if k not in {"original_text", "questions"}}
        | {"affected_question_ids": [qid for qid, _ in task["questions"]]}
        for task in tasks.values()
    ]
    write_json(run / args.dataset / "inventory.json", inventory)
    print(
        json.dumps(
            {
                "dataset": args.dataset,
                "unique_nodes": len(tasks),
                "affected_questions": sum(len(task["questions"]) for task in tasks.values()),
            }
        ),
        flush=True,
    )
    if args.inventory_only:
        return
    completed = 0
    failed = []
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(process_task, repo, run, config, tokenizer, task): key
            for key, task in tasks.items()
        }
        for future in as_completed(futures):
            key = futures[future]
            try:
                saved, reused = future.result()
            except (ProviderFailure, ValueError, RuntimeError) as error:
                failed.append({"article_id": key[0], "node_id": key[1], "error": str(error)})
                print(
                    f"FAILED {args.dataset}/{key[0]}/{key[1]}: {type(error).__name__}", flush=True
                )
            else:
                completed += 1
                print(
                    f"{args.dataset} {completed}/{len(tasks)}: "
                    + str(saved["summary_t5_tokens"])
                    + (" cached" if reused else ""),
                    flush=True,
                )
    write_json(
        run / args.dataset / "summary_status.json",
        {
            "dataset": args.dataset,
            "unique_nodes": len(tasks),
            "completed": completed,
            "failed": failed,
        },
    )
    if failed:
        raise RuntimeError(f"{len(failed)} node summaries need retry")
    patches = []
    for task in tasks.values():
        path = (
            run
            / "summaries"
            / args.dataset
            / task["article_id"]
            / task["node_id"]
            / "accepted.json"
        )
        saved = json.loads(path.read_text(encoding="utf-8"))
        patches.append(
            {
                key: saved[key]
                for key in (
                    "article_id",
                    "node_id",
                    "source_tree_sha256",
                    "original_sha256",
                    "summary",
                    "summary_sha256",
                    "summary_t5_tokens",
                    "affected_question_ids",
                )
            }
        )
    write_json(
        run / args.dataset / "patches.json",
        {
            "dataset": args.dataset,
            "policy": "reader_facing_resummary_keep_original_embeddings",
            "reader": config["reader"]["model"],
            "reader_revision": config["reader"]["revision"],
            "target_t5_tokens": 320,
            "patches": patches,
        },
    )
    print(f"PATCHES_READY {args.dataset} {len(patches)}", flush=True)


if __name__ == "__main__":
    main()
