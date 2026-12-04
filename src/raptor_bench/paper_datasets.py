"""Manifest-bound adapters for QASPER full papers and NarrativeQA full stories."""

import csv
import hashlib
import html
import io
import json
import re
import tarfile
from collections import defaultdict
from html.parser import HTMLParser
from pathlib import Path

from .config import Example, Source


def sha(blob: bytes) -> str:
    """Hash exact source bytes before adapting them."""
    return hashlib.sha256(blob).hexdigest()


def checked_file(path: Path, expected: dict) -> bytes:
    """Read a source file only if size and SHA-256 match the manifest."""
    blob = path.read_bytes()
    if len(blob) != expected["bytes"] or sha(blob) != expected["sha256"]:
        raise ValueError(f"Frozen source file changed: {path.name}")
    return blob


def checked_archive(path: Path, expected: dict) -> None:
    """Validate a large archive by streaming its bytes before opening members."""
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
            size += len(block)
    if size != expected["bytes"] or digest.hexdigest() != expected["sha256"]:
        raise ValueError(f"Frozen source archive changed: {path.name}")


def _normalize(text: str) -> str:
    """Use stable line breaks without changing source words or punctuation."""
    return text.replace("\r\n", "\n").replace("\r", "\n").strip()


def qasper_document(record: dict) -> str:
    """Render title, abstract, ordered sections, and caption text as one paper."""
    parts = [record["title"], record["abstract"]]
    for section in record["full_text"]:
        parts.append(section["section_name"])
        parts.extend(section["paragraphs"])
    parts.extend(item["caption"] for item in record.get("figures_and_tables", []))
    text = "\n\n".join(_normalize(str(part)) for part in parts if str(part).strip())
    if not text:
        raise ValueError("QASPER paper has no rendered text")
    return text


def qasper_answers(question: dict) -> list[str]:
    """Return human references for local diagnostics; use official scorer for F1."""
    answers = []
    for annotation in question["answers"]:
        gold = annotation["answer"]
        if gold["unanswerable"]:
            value = "Unanswerable"
        elif gold["yes_no"] is not None:
            value = "Yes" if gold["yes_no"] else "No"
        elif gold["extractive_spans"]:
            value = ", ".join(gold["extractive_spans"])
        else:
            value = gold["free_form_answer"]
        if not value:
            raise ValueError(f"Empty QASPER reference for {question['question_id']}")
        answers.append(value)
    return list(dict.fromkeys(answers))


class _StoryHTML(HTMLParser):
    """Extract story text while dropping non-content HTML tags."""

    BREAKS = {"p", "br", "div", "tr", "h1", "h2", "h3", "li", "pre", "blockquote"}
    IGNORE = {"script", "style", "noscript", "head"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self.hidden = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in self.IGNORE:
            self.hidden += 1
        if tag in self.BREAKS:
            self.parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag in self.IGNORE and self.hidden:
            self.hidden -= 1
        if tag in self.BREAKS:
            self.parts.append("\n")

    def handle_data(self, data: str) -> None:
        if not self.hidden:
            self.parts.append(data)


def narrative_document(raw: bytes, metadata: dict) -> tuple[str, dict]:
    """Decode a full story, strip HTML, and crop at available official markers."""
    encoding = "utf-8"
    try:
        source = raw.decode(encoding)
    except UnicodeDecodeError:
        encoding = "latin-1"
        source = raw.decode(encoding)
    is_html = bool(re.search(r"<\s*(?:html|body|div|p|pre)\b", source[:4096], re.I))
    if is_html:
        parser = _StoryHTML()
        parser.feed(source)
        source = "".join(parser.parts)
    source = html.unescape(source)
    source = re.sub(r"[ \t]+", " ", source)
    source = re.sub(r"\n[ \t]*\n(?:[ \t]*\n)+", "\n\n", source)
    source = _normalize(source)
    start_marker = metadata["story_start"].strip()
    end_marker = metadata["story_end"].strip()
    lower = source.casefold()
    start = lower.find(start_marker.casefold()) if start_marker else -1
    end = lower.rfind(end_marker.casefold()) if end_marker else -1
    start_found, end_found = start >= 0, end >= 0
    if start_found and end_found and end > start:
        source = source[start : end + len(end_marker)]
    elif start_found:
        source = source[start:]
    elif end_found:
        source = source[: end + len(end_marker)]
    source = _normalize(source)
    if not source:
        raise ValueError(f"Empty NarrativeQA story {metadata['document_id']}")
    return source, {
        "encoding": encoding,
        "html": is_html,
        "start_found": start_found,
        "end_found": end_found,
        "rendered_bytes": len(source.encode("utf-8")),
        "rendered_sha256": sha(source.encode("utf-8")),
    }


def load_paper_cohort(
    repo: Path,
    dataset: str,
    role: str,
    manifest_sha256: str,
    article_ids: set[str] | None = None,
) -> tuple[list[Example], dict[str, dict]]:
    """Load only manifest-selected documents and questions after source checks.

    Returns examples and per-document source hashes/cleaning diagnostics. Raises
    on any source drift, missing ID, split mismatch, or duplicate question.
    """
    manifest_path = repo / "data/paper_benchmarks_manifest.json"
    manifest_blob = manifest_path.read_bytes()
    if sha(manifest_blob) != manifest_sha256:
        raise ValueError("Paper benchmark manifest SHA-256 changed")
    manifest = json.loads(manifest_blob)
    if dataset not in {"qasper", "narrativeqa"} or role not in {"pilot", "report"}:
        raise ValueError("Unknown paper benchmark dataset or cohort")
    entry = manifest["datasets"][dataset]
    selection = entry["selection"][role]
    full_selection = {
        item["article_id"]: set(item["question_ids"]) for item in selection["articles"]
    }
    if len(full_selection) != len(selection["articles"]):
        raise ValueError("Duplicate selected article")
    if article_ids is not None and (not article_ids or not article_ids <= full_selection.keys()):
        raise ValueError("Requested paper article IDs are not in the frozen cohort")
    selected = {
        article: ids
        for article, ids in full_selection.items()
        if article_ids is None or article in article_ids
    }
    root = repo / "data/upstream"
    examples: list[Example] = []
    diagnostics: dict[str, dict] = {}
    if dataset == "qasper":
        split = selection["official_split"]
        file_info = entry["files"][split]
        archive_info = entry["archives"][file_info["archive"]]
        if len(selected) == 0:
            raise ValueError("Empty QASPER selection")
        with tarfile.open(
            fileobj=io.BytesIO(checked_file(root / file_info["archive"], archive_info))
        ) as archive:
            raw = archive.extractfile(file_info["member"]).read()
        if len(raw) != file_info["bytes"] or sha(raw) != file_info["sha256"]:
            raise ValueError("QASPER split member changed")
        records = json.loads(raw)
        for article, ids in selected.items():
            if article not in records:
                raise ValueError(f"QASPER paper missing: {article}")
            record = records[article]
            actual = {q["question_id"] for q in record["qas"]}
            if actual != ids:
                raise ValueError(f"QASPER question IDs differ for {article}")
            text = qasper_document(record)
            diagnostics[article] = {
                "rendered_sha256": sha(text.encode("utf-8")),
                "rendered_bytes": len(text.encode("utf-8")),
            }
            for qa in record["qas"]:
                examples.append(
                    Example(
                        id=qa["question_id"],
                        dataset=dataset,
                        group=article,
                        question=qa["question"],
                        answers=qasper_answers(qa),
                        sources=[Source(id=article, title=record["title"], text=text)],
                    )
                )
    else:
        document_info = entry["metadata_files"]["narrativeqa-documents.csv"]
        qaps_info = entry["metadata_files"]["narrativeqa-qaps.csv"]
        docs = list(
            csv.DictReader(
                io.StringIO(
                    checked_file(root / "narrativeqa-documents.csv", document_info).decode("utf-8"),
                    newline="",
                )
            )
        )
        qaps = list(
            csv.DictReader(
                io.StringIO(
                    checked_file(root / "narrativeqa-qaps.csv", qaps_info).decode("utf-8"),
                    newline="",
                )
            )
        )
        docs_by_id = {row["document_id"]: row for row in docs}
        q_by_article = defaultdict(list)
        for row_number, qa in enumerate(qaps, start=2):
            article = qa["document_id"]
            if article in selected:
                q_by_article[article].append((f"{article}:qaps-row-{row_number}", qa))
        archive_info = entry["full_stories"]
        checked_archive(root / archive_info["archive"], archive_info)
        with tarfile.open(root / archive_info["archive"], "r:gz") as archive:
            for article, ids in selected.items():
                if article not in docs_by_id:
                    raise ValueError(f"NarrativeQA document missing: {article}")
                metadata = docs_by_id[article]
                if metadata["set"] != selection["official_split"]:
                    raise ValueError(f"NarrativeQA split mismatch: {article}")
                questions = q_by_article[article]
                if {qid for qid, _ in questions} != ids:
                    raise ValueError(f"NarrativeQA question IDs differ: {article}")
                story_info = archive_info["selected_story_files"][article]
                raw = archive.extractfile(story_info["member"]).read()
                if len(raw) != story_info["bytes"] or sha(raw) != story_info["sha256"]:
                    raise ValueError(f"NarrativeQA full story changed: {article}")
                text, record = narrative_document(raw, metadata)
                diagnostics[article] = record
                for qid, qa in questions:
                    examples.append(
                        Example(
                            id=qid,
                            dataset=dataset,
                            group=article,
                            question=qa["question"],
                            answers=[qa["answer1"], qa["answer2"]],
                            sources=[Source(id=article, title=metadata["wiki_title"], text=text)],
                        )
                    )
    expected = {(article, qid) for article, ids in selected.items() for qid in ids}
    actual = {(example.group, example.id) for example in examples}
    if actual != expected or len(actual) != len(examples):
        raise ValueError("Adapted paper benchmark cohort differs from manifest")
    return examples, diagnostics
