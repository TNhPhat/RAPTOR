"""Validated configuration and records. Credentials are referenced, never serialized."""

from pathlib import Path
from urllib.parse import urlsplit

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

LONGBENCH_DATASETS = ("hotpotqa", "2wikimqa")
FROZEN_DATASETS = ("quality", "qasper", "narrativeqa", *LONGBENCH_DATASETS)


class Record(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Source(Record):
    id: str
    text: str = Field(min_length=1)
    title: str = ""


class Example(Record):
    id: str
    dataset: str
    group: str
    question: str = Field(min_length=1)
    sources: list[Source] = Field(min_length=1)
    options: list[str] = Field(default_factory=list)
    answers: list[str] = Field(min_length=1)
    hard: bool = False

    @model_validator(mode="after")
    def validate_task(self):
        if self.dataset not in (*FROZEN_DATASETS, "musique"):
            raise ValueError("Unknown dataset")
        if self.dataset == "quality" and (
            len(self.options) != 4 or self.answers[0] not in list("ABCD")
        ):
            raise ValueError("QuALITY needs four options and an A-D answer")
        if len({s.id for s in self.sources}) != len(self.sources):
            raise ValueError("Duplicate source IDs")
        return self


class ProviderConfig(Record):
    base_url: str
    completion_path: str = "/chat/completions"
    models_url: str | None = None
    key_env: str = "FEATHERLESS_KEY"
    model: str
    temperature: float | None = 0
    max_output_tokens: int = Field(default=256, ge=1, le=8192)
    timeout_seconds: float = Field(default=120, gt=0)
    extra_body: dict = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_route(self):
        base = urlsplit(self.base_url)
        if (
            base.scheme != "https"
            or not base.hostname
            or base.query
            or base.username
            or base.fragment
        ):
            raise ValueError("Use a credential-free HTTPS base_url without query parameters")
        if not self.completion_path.startswith("/") or ".." in self.completion_path:
            raise ValueError("completion_path must be an absolute relative path")
        if any(x in self.completion_path for x in (":", "?", "#")):
            raise ValueError("completion_path cannot change host or contain query/fragment")
        if self.models_url:
            catalog = urlsplit(self.models_url)
            if (catalog.scheme, catalog.netloc) != (base.scheme, base.netloc):
                raise ValueError("Catalog must share the approved API origin")
            if catalog.query or catalog.username:
                raise ValueError("Catalog URL cannot contain credentials or query")
        if set(self.extra_body) & {"model", "messages", "stream", "max_tokens", "temperature"}:
            raise ValueError("extra_body cannot override controlled benchmark fields")
        return self


class TreeConfig(Record):
    chunk_tokens: int = Field(default=100, ge=4)
    reduction_dimension: int = Field(default=10, ge=2)
    max_clusters: int = Field(default=50, ge=2)
    membership_threshold: float = Field(default=0.1, gt=0, lt=1)
    max_layers: int = Field(default=5, ge=1, le=10)
    cluster_tokens: int = Field(default=3500, ge=100)


class EmbeddingConfig(Record):
    model: str = "sentence-transformers/multi-qa-mpnet-base-cos-v1"
    revision: str = "main"
    device: str = "cpu"


class Limits(Record):
    max_calls: int = Field(default=0, ge=0)
    max_input_tokens: int = Field(default=0, ge=0)
    max_output_tokens: int = Field(default=0, ge=0)


class Config(Record):
    reader: ProviderConfig
    summarizer: ProviderConfig | None = None
    embedding: EmbeddingConfig = Field(default_factory=EmbeddingConfig)
    tree: TreeConfig = Field(default_factory=TreeConfig)
    limits: Limits = Field(default_factory=Limits)
    budget_tokens: int = Field(default=2000, gt=0)
    methods: list[str] = Field(default_factory=lambda: ["bm25", "dense", "raptor"])
    seed: int = 42

    @model_validator(mode="after")
    def validate_methods(self):
        if not self.methods or len(set(self.methods)) != len(self.methods):
            raise ValueError("methods must be nonempty and unique")
        if set(self.methods) - {"bm25", "dense", "raptor"}:
            raise ValueError("Unsupported retrieval method")
        return self


def load_config(path: Path) -> Config:
    """Load YAML without environment interpolation or secret values."""
    return Config.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
