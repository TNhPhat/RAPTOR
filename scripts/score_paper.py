"""Score saved C/D answers against the frozen QASPER or NarrativeQA cohort."""

import argparse
import csv
import hashlib
import io
import json
import os
import tarfile
from collections import defaultdict
from pathlib import Path
from types import ModuleType

import yaml


def digest(blob: bytes) -> str:
    return hashlib.sha256(blob).hexdigest()


def checked(path: Path, expected: dict) -> bytes:
    blob = path.read_bytes()
    if len(blob) != expected["bytes"] or digest(blob) != expected["sha256"]:
        raise ValueError(f"Frozen source changed: {path.name}")
    return blob


def predictions(path: Path, selection: dict, dataset: str, role: str) -> dict[str, dict]:
    expected = {
        qid: article["article_id"]
        for article in selection["articles"]
        for qid in article["question_ids"]
    }
    rows = defaultdict(dict)
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        row = json.loads(line)
        qid, condition = row["question_id"], row["condition"]
        if (
            qid not in expected
            or row["article_id"] != expected[qid]
            or condition not in "CD"
            or row["dataset"] != dataset
            or row["cohort"] != f"{dataset}/{role}"
            or condition in rows[qid]
            or not isinstance(row["generated_text"], str)
        ):
            raise ValueError(f"Invalid prediction row {number}: {qid}/{condition}")
        rows[qid][condition] = row
    if set(rows) != set(expected) or any(set(pair) != {"C", "D"} for pair in rows.values()):
        raise ValueError("Predictions do not cover every frozen question with C and D")
    return rows


def load_selection(
    entry: dict,
    dataset: str,
    role: str,
    manifest_sha256: str,
    evaluated_cohort_path: Path | None,
) -> tuple[dict, str]:
    """Load the frozen selection or validate an explicit evaluated subset."""
    frozen = entry["selection"][role]
    if evaluated_cohort_path is None:
        return frozen, "full_frozen_cohort"
    if role != "report":
        raise ValueError("An evaluated-cohort file is only valid for the report role")
    cohort_file = json.loads(evaluated_cohort_path.read_text(encoding="utf-8"))
    if cohort_file.get("schema_version") != 1:
        raise ValueError("Unsupported evaluated-cohort schema")
    try:
        cohort = cohort_file["datasets"][dataset]
        selection = cohort["selection"]
    except (KeyError, TypeError) as error:
        raise ValueError(f"Evaluated cohort does not contain {dataset}") from error
    if (
        cohort.get("role") != role
        or cohort.get("source_manifest_sha256") != manifest_sha256
        or selection.get("official_split") != frozen["official_split"]
    ):
        raise ValueError("Evaluated cohort provenance differs from the frozen selection")

    frozen_ids = {
        qid: str(article["article_id"])
        for article in frozen["articles"]
        for qid in article["question_ids"]
    }
    selected_ids: set[str] = set()
    selected_articles: set[str] = set()
    for article in selection.get("articles", []):
        article_id = str(article.get("article_id", ""))
        question_ids = article.get("question_ids", [])
        if not article_id or article_id in selected_articles or not question_ids:
            raise ValueError("Evaluated cohort has an empty or duplicate article")
        selected_articles.add(article_id)
        for question_id in question_ids:
            if question_id in selected_ids or frozen_ids.get(question_id) != article_id:
                raise ValueError(
                    f"Evaluated cohort has an unknown or duplicate question: {question_id}"
                )
            selected_ids.add(question_id)
    if not selected_ids:
        raise ValueError("Evaluated cohort is empty")
    return selection, cohort.get("scope", "evaluated_subset")


def qasper_gold(repo: Path, entry: dict, selection: dict):
    info = entry["files"][selection["official_split"]]
    archive = repo / "data/upstream" / info["archive"]
    with tarfile.open(
        fileobj=io.BytesIO(checked(archive, entry["archives"][info["archive"]]))
    ) as source:
        blob = source.extractfile(info["member"]).read()
        evaluator_blob = (
            source.extractfile(entry["evaluator"]["member"]).read()
            if info["archive"] == entry["evaluator"]["archive"]
            else None
        )
    if len(blob) != info["bytes"] or digest(blob) != info["sha256"]:
        raise ValueError("QASPER gold member changed")
    if evaluator_blob is None:
        eval_info = entry["evaluator"]
        eval_archive = repo / "data/upstream" / eval_info["archive"]
        with tarfile.open(
            fileobj=io.BytesIO(checked(eval_archive, entry["archives"][eval_info["archive"]]))
        ) as source:
            evaluator_blob = source.extractfile(eval_info["member"]).read()
    eval_info = entry["evaluator"]
    if len(evaluator_blob) != eval_info["bytes"] or digest(evaluator_blob) != eval_info["sha256"]:
        raise ValueError("QASPER official evaluator changed")
    module_name = "frozen_qasper_evaluator"
    module = ModuleType(module_name)
    exec(compile(evaluator_blob, module_name, "exec"), module.__dict__)
    data = json.loads(blob)
    selected = {
        article["article_id"]: data[article["article_id"]] for article in selection["articles"]
    }
    gold = module.get_answers_and_evidence(selected, False)
    return module, gold, digest(evaluator_blob)


def narrative_gold(repo: Path, entry: dict, selection: dict):
    info = entry["metadata_files"]["narrativeqa-qaps.csv"]
    blob = checked(repo / "data/upstream/narrativeqa-qaps.csv", info)
    selected = {qid for article in selection["articles"] for qid in article["question_ids"]}
    gold = {}
    for number, qa in enumerate(
        csv.DictReader(io.StringIO(blob.decode("utf-8"), newline="")), start=2
    ):
        qid = f"{qa['document_id']}:qaps-row-{number}"
        if qid in selected:
            gold[qid] = [qa["answer1"], qa["answer2"]]
    if set(gold) != selected:
        raise ValueError("NarrativeQA references differ from manifest")
    return gold


def narrative_metrics(answer: str, references: list[str]) -> dict[str, float]:
    import nltk
    import rouge
    from nltk.translate.bleu_score import SmoothingFunction, sentence_bleu
    from nltk.translate.meteor_score import meteor_score

    tokens = nltk.word_tokenize(answer)
    reference_tokens = [nltk.word_tokenize(value) for value in references]
    smooth = SmoothingFunction().method1
    rouge_l = rouge.Rouge(
        metrics=["rouge-l"],
        max_n=4,
        limit_length=True,
        length_limit=100,
        length_limit_type="words",
        apply_avg=True,
        apply_best=True,
        alpha=0.5,
        weight_factor=1.2,
        stemming=True,
    )
    result = {"bleu_1": [], "bleu_4": [], "rouge_l": [], "meteor": []}
    for ref, ref_tokens in zip(references, reference_tokens, strict=True):
        if not tokens:
            for key in result:
                result[key].append(0.0)
            continue
        result["bleu_1"].append(
            sentence_bleu([ref_tokens], tokens, weights=(1, 0, 0, 0), smoothing_function=smooth)
        )
        result["bleu_4"].append(
            sentence_bleu(
                [ref_tokens], tokens, weights=(0.25, 0.25, 0.25, 0.25), smoothing_function=smooth
            )
        )
        result["meteor"].append(meteor_score([ref_tokens], tokens))
        try:
            result["rouge_l"].append(rouge_l.get_scores(answer, ref)["rouge-l"]["f"])
        except ValueError:
            result["rouge_l"].append(0.0)
    return {key: max(scores) for key, scores in result.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True, type=Path)
    parser.add_argument("--dataset", required=True, choices=("qasper", "narrativeqa"))
    parser.add_argument("--role", required=True, choices=("pilot", "report"))
    parser.add_argument(
        "--evaluated-cohort",
        type=Path,
        help="Optional exact-ID report subset manifest; default is the full frozen cohort.",
    )
    parser.add_argument("--predictions", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    repo = args.repo.resolve()
    manifest_blob = (repo / "data/paper_benchmarks_manifest.json").read_bytes()
    manifest = json.loads(manifest_blob)
    entry = manifest["datasets"][args.dataset]
    manifest_sha256 = digest(manifest_blob)
    selection, scope = load_selection(
        entry,
        args.dataset,
        args.role,
        manifest_sha256,
        args.evaluated_cohort,
    )
    rows = predictions(args.predictions, selection, args.dataset, args.role)
    reader = yaml.safe_load((repo / "config/final.yaml").read_bytes())["reader"]
    diagnostics = {
        condition: {
            "empty_answers": sum(
                not pair[condition]["generated_text"].strip() for pair in rows.values()
            ),
            "output_cap_reached": sum(
                pair[condition]["output_tokens"] >= reader["max_new_tokens"] + 1
                for pair in rows.values()
            ),
            "max_input_tokens": max(pair[condition]["input_tokens"] for pair in rows.values()),
            "reader_seconds_total": sum(
                pair[condition]["reader_seconds"] for pair in rows.values()
            ),
        }
        for condition in "CD"
    }
    scores = {}
    provenance = {
        "dataset": args.dataset,
        "cohort": args.role,
        "official_split": selection["official_split"],
        "scope": scope,
        "manifest_sha256": manifest_sha256,
        "evaluated_cohort_sha256": (
            digest(args.evaluated_cohort.read_bytes()) if args.evaluated_cohort else None
        ),
        "predictions_sha256": digest(args.predictions.read_bytes()),
    }
    if args.dataset == "qasper":
        evaluator, gold, evaluator_hash = qasper_gold(repo, entry, selection)
        provenance["scorer"] = "official QASPER v0.3 evaluator"
        provenance["evaluator_sha256"] = evaluator_hash
        for condition in "CD":
            predicted = {
                qid: {"answer": pair[condition]["generated_text"], "evidence": []}
                for qid, pair in rows.items()
            }
            official = evaluator.evaluate(gold, predicted)
            scores[condition] = {
                key: official[key]
                for key in ("Answer F1", "Answer F1 by type", "Missing predictions")
            }
    else:
        os.environ["NLTK_DATA"] = str(repo / ".cache/nltk_data")
        import nltk
        import rouge

        gold = narrative_gold(repo, entry, selection)
        provenance.update(
            {
                "scorer": "AllenNLP NarrativeQA adaptation; per-reference maxima",
                "nltk_version": nltk.__version__,
                "rouge_version": rouge.__version__,
                "bleu_smoothing": "NLTK SmoothingFunction.method1",
                "bleu_4_weights": [0.25] * 4,
                "meteor_tokenizer": "nltk.word_tokenize",
                "nltk_data_sha256": {
                    name: digest((repo / ".cache/nltk_data" / name).read_bytes())
                    for name in (
                        "tokenizers/punkt.zip",
                        "tokenizers/punkt_tab.zip",
                        "corpora/wordnet.zip",
                    )
                },
            }
        )
        for condition in "CD":
            values = [
                narrative_metrics(pair[condition]["generated_text"], gold[qid])
                for qid, pair in rows.items()
            ]
            scores[condition] = {
                key: sum(item[key] for item in values) / len(values)
                for key in ("rouge_l", "bleu_1", "bleu_4", "meteor")
            }
    output = {
        **provenance,
        "documents": len(selection["articles"]),
        "questions": len(rows),
        "reader_diagnostics": diagnostics,
        "evidence_scored": False,
        "scores": scores,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
