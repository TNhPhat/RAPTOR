import json
from pathlib import Path

import httpx
import numpy as np
import pytest

from raptor_bench.config import Example, Limits, ProviderConfig, Source, TreeConfig
from raptor_bench.data import load_examples, prepare
from raptor_bench.demo import FixtureEncoder, WordTokenizer, run_demo
from raptor_bench.indexing import Node, build_tree, chunks, make_leaves, semantic_clusters
from raptor_bench.io import read_json, write_json
from raptor_bench.providers import Budget, BudgetExceeded, Gateway, ProviderFailure
from raptor_bench.retrieval import render, retrieve
from raptor_bench.runner import qa_messages, report
from raptor_bench.scoring import answer_f1, paired_interval, score_answer


@pytest.fixture
def example():
    return Example(
        id="q:1",
        dataset="quality",
        group="g1",
        question="Library color?",
        sources=[Source(id="s", text="The library is red.")],
        options=["red", "blue", "green", "black"],
        answers=["A"],
    )


def test_no_gold_in_prompt(example):
    changed = example.model_copy(update={"answers": ["D"], "hard": True})
    assert qa_messages(example, "context") == qa_messages(changed, "context")


def test_strict_scoring_and_aliases(example):
    assert answer_f1("The red, red boat", "red boat") == pytest.approx(0.8)
    assert not score_answer('```json\n{"answer":"A"}\n```', example)["valid"]
    assert not score_answer('{"answer":"A","extra":1}', example)["valid"]
    assert score_answer('{"answer":"B"}', example)["score"] == 0
    item = example.model_copy(
        update={"dataset": "musique", "options": [], "answers": ["London", "City of London"]}
    )
    assert score_answer('{"answer":"City of London"}', item)["score"] == 1


def test_source_offsets_long_sentences_and_budget():
    text = "Đây là câu một! This is a long sentence that will split. Next."
    spans = chunks(text, WordTokenizer(), 5)
    assert "".join(text[a:b] for a, b in spans) == text
    assert all(WordTokenizer().count(text[a:b]) <= 5 for a, b in spans)
    nodes = [Node("a", "red " * 20, [1, 0], 0), Node("b", "blue", [0, 1], 0)]
    encoder = type("E", (), {"encode": lambda *_: np.array([[1, 0]])})()
    context, trace = retrieve("red", nodes, "dense", encoder, WordTokenizer(), 10)
    assert context == "" and trace["context_tokens"] == 0
    context, _ = retrieve("red", nodes, "dense", encoder, WordTokenizer(), 30)
    assert context == render(nodes)


def test_parent_provenance_and_summary_failures():
    text = " ".join(f"City {i} has a library." for i in range(12))
    encoder, tokenizer = FixtureEncoder([text]), WordTokenizer()
    leaves = make_leaves([Source(id="x", text=text)], encoder, tokenizer, 5)
    assert all(n.text == text[n.start : n.end] for n in leaves)

    def clusterer(vectors, *_):
        return [list(range(len(vectors)))]

    config = TreeConfig(reduction_dimension=2, max_layers=1)
    tree, _ = build_tree(
        leaves, encoder, tokenizer, config, lambda _: "Library summary.", 42, clusterer
    )
    assert set(tree[-1].children) == {n.id for n in leaves}
    assert tree[-1].source_ids == ["x"]
    with pytest.raises(ValueError, match="Empty summary"):
        build_tree(leaves, encoder, tokenizer, config, lambda _: "", 42, clusterer)


def test_actual_global_local_umap_gmm_seeded():
    vectors = np.random.default_rng(12).normal(size=(15, 8))
    config = TreeConfig(reduction_dimension=2, max_clusters=4)
    first = semantic_clusters(vectors, config, 42)
    assert first == semantic_clusters(vectors, config, 42)
    assert {i for group in first for i in group} == set(range(15))


def test_manifest_is_frozen_deterministic_and_group_disjoint(tmp_path):
    rows = [
        {
            "article_id": str(i),
            "set_unique_id": f"w-{i}",
            "article": f"Source {i}.",
            "questions": [{"question": f"Q {i}", "options": list("abcd"), "gold_label": 1}],
        }
        for i in range(8)
    ]
    source = tmp_path / "quality.jsonl"
    source.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    pilot = tmp_path / "pilot.json"
    a = prepare(source, pilot, "quality", "train", "pilot", 2)
    b = prepare(source, tmp_path / "copy.json", "quality", "train", "pilot", 2)
    assert a == b
    c = prepare(source, tmp_path / "final.json", "quality", "dev", "final", 3, excludes=[pilot])
    assert {e["group"] for e in a["examples"]}.isdisjoint({e["group"] for e in c["examples"]})
    with pytest.raises(ValueError, match="exists"):
        prepare(source, pilot, "quality", "train", "pilot", 2)
    with pytest.raises(ValueError, match="train"):
        prepare(source, tmp_path / "bad.json", "quality", "dev", "calibration", 2)


def test_musique_gold_support_and_decomposition_are_not_source(tmp_path):
    source = tmp_path / "musique.jsonl"
    row = {
        "id": "2hop-1",
        "question": "Where?",
        "answer": "Rome",
        "answer_aliases": ["Roma"],
        "answerable": True,
        "question_decomposition": [{"answer": "HIDDEN"}],
        "paragraphs": [
            {
                "idx": 0,
                "title": "Italy",
                "paragraph_text": "Rome is in Italy.",
                "is_supporting": True,
            }
        ],
    }
    source.write_text(json.dumps(row), encoding="utf-8")
    item = load_examples(source, "musique")[0]
    assert item.answers == ["Rome", "Roma"]
    assert item.sources[0].text.startswith("Italy\n")
    assert "HIDDEN" not in json.dumps(item.model_dump())
    assert "is_supporting" not in json.dumps(item.model_dump())


def api(tmp_path, monkeypatch, handler, limits=None):
    monkeypatch.setenv("TEST_KEY", "synthetic-credential")
    config = ProviderConfig(
        base_url="https://api.featherless.ai/v1",
        key_env="TEST_KEY",
        model="fixture/model",
    )
    ledger = Budget(
        tmp_path / "budget.json",
        limits or Limits(max_calls=4, max_input_tokens=10000, max_output_tokens=10000),
    )
    return Gateway(
        config,
        tmp_path / "cache",
        ledger,
        WordTokenizer(),
        tmp_path / "events.jsonl",
        transport=httpx.MockTransport(handler),
        sleeper=lambda _: None,
    )


def response():
    return {
        "id": "fake",
        "object": "chat.completion",
        "created": 0,
        "model": "fixture-v1",
        "choices": [
            {
                "index": 0,
                "finish_reason": "stop",
                "message": {"role": "assistant", "content": '{"answer":"A"}'},
            }
        ],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
    }


def test_gateway_route_caching_and_secret_safety(tmp_path, monkeypatch):
    requests = []

    def handler(request):
        requests.append(request)
        return httpx.Response(200, json=response())

    client = api(tmp_path, monkeypatch, handler)
    try:
        assert not client.complete([{"role": "user", "content": "hello"}], "answer")["cache_hit"]
        assert client.complete([{"role": "user", "content": "hello"}], "answer")["cache_hit"]
        assert len(requests) == 1
        assert requests[0].url.path == "/v1/chat/completions"
        assert requests[0].headers["authorization"] == "Bearer synthetic-credential"
        for file in tmp_path.rglob("*.json*"):
            assert "synthetic-credential" not in file.read_text()
    finally:
        client.close()


@pytest.mark.parametrize(
    "status,attempts", [(400, 1), (401, 1), (402, 1), (403, 1), (429, 3), (503, 3)]
)
def test_bounded_retry_and_no_provider_error_leak(tmp_path, monkeypatch, status, attempts):
    client = api(
        tmp_path, monkeypatch, lambda _: httpx.Response(status, json={"error": "private-error"})
    )
    try:
        with pytest.raises(ProviderFailure) as error:
            client.complete([{"role": "user", "content": "hello"}], "answer")
        assert "private-error" not in str(error.value)
        assert read_json(tmp_path / "budget.json")["attempts"] == attempts
    finally:
        client.close()


def test_budget_disabled_and_persistent(tmp_path, monkeypatch):
    requests = []
    client = api(tmp_path, monkeypatch, lambda r: requests.append(r), Limits())
    try:
        with pytest.raises(BudgetExceeded):
            client.complete([{"role": "user", "content": "hello"}], "answer")
        assert not requests
    finally:
        client.close()
    limits = Limits(max_calls=1, max_input_tokens=10, max_output_tokens=10)
    Budget(tmp_path / "persist.json", limits).reserve(1, 1)
    with pytest.raises(BudgetExceeded):
        Budget(tmp_path / "persist.json", limits).reserve(1, 1)


def test_config_cannot_redirect_key_or_override_model():
    with pytest.raises(ValueError, match="origin"):
        ProviderConfig(
            base_url="https://good.example", model="m", models_url="https://bad.example/models"
        )
    with pytest.raises(ValueError, match="override"):
        ProviderConfig(base_url="https://good.example", model="m", extra_body={"model": "bad"})


def test_report_keeps_missing_and_invalid_in_denominator(tmp_path):
    contract = {
        "config": {"methods": ["dense", "raptor"], "seed": 42},
        "examples": [
            {"id": "1", "group": "a", "dataset": "quality", "hard": False},
            {"id": "2", "group": "b", "dataset": "quality", "hard": True},
        ],
    }
    write_json(tmp_path / "run_manifest.json", {"contract": contract})
    (tmp_path / "predictions.jsonl").write_text(
        json.dumps(
            {
                "id": "1",
                "method": "dense",
                "score": 1.0,
                "em": 1.0,
                "valid": True,
                "status": "completed",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    result = report(tmp_path)
    assert not result["complete"]
    assert result["methods"]["dense"]["score"] == 0.5
    assert result["methods"]["dense"]["completed_only_score"] == 1
    assert result["methods"]["raptor"]["missing"] == 2
    assert result["paired"]["delta"] == -0.5
    assert paired_interval([{"group": "x", "dense": 0, "raptor": 1}])["ci95"] is None


def test_demo_is_synthetic_and_exercises_three_retrievers(tmp_path):
    result = run_demo(tmp_path)
    assert result["summary_count"] > 0
    assert "NOT MODEL PERFORMANCE" in result["evidence"]
    assert set(read_json(tmp_path / "synthetic_demo.json")["methods"]) == {
        "bm25",
        "dense",
        "raptor",
    }


def test_complete_runner_resume_and_protocol_guard(tmp_path, monkeypatch, example):
    from raptor_bench import runner
    from raptor_bench.config import Config

    monkeypatch.setenv("TEST_KEY", "synthetic-credential")
    requests = []

    def handler(request):
        requests.append(request)
        body = json.loads(request.content)
        result = response()
        if body["messages"][0]["content"].startswith("Summarize"):
            result["choices"][0]["message"]["content"] = "The synthetic library is red."
        return httpx.Response(200, json=result)

    def fake_gateway(*args, **kwargs):
        return Gateway(
            *args, **kwargs, transport=httpx.MockTransport(handler), sleeper=lambda _: None
        )

    monkeypatch.setattr(runner, "Gateway", fake_gateway)
    monkeypatch.setattr(runner, "Tokenizer", WordTokenizer)
    monkeypatch.setattr(
        runner,
        "SBERTEncoder",
        lambda **_: FixtureEncoder(
            [
                "The synthetic library is red. Library color? "
                + " ".join(f"City {i}" for i in range(20))
            ]
        ),
    )
    example = example.model_copy(
        update={
            "sources": [
                Source(id="s", text=" ".join(f"City {i} has a red library." for i in range(14)))
            ]
        }
    )
    manifest = tmp_path / "manifest.json"
    write_json(manifest, {"synthetic": True, "examples": [example.model_dump()]})
    config = Config(
        reader=ProviderConfig(
            base_url="https://gateway.example/api", key_env="TEST_KEY", model="fake"
        ),
        limits=Limits(max_calls=100, max_input_tokens=100000, max_output_tokens=100000),
        tree=TreeConfig(reduction_dimension=2, chunk_tokens=7),
        budget_tokens=100,
    )
    result = runner.execute(config, manifest, tmp_path / "run")
    assert result["complete"]
    assert all(row["requested"] == 1 for row in result["methods"].values())
    assert any(
        json.loads(line)["summary_nodes"] > 0
        for line in (tmp_path / "run/tree_stats.jsonl").read_text().splitlines()
    )
    calls = len(requests)
    assert runner.execute(config, manifest, tmp_path / "run")["complete"]
    assert len(requests) == calls
    changed = config.model_copy(update={"budget_tokens": 50})
    with pytest.raises(ValueError, match="another config"):
        runner.execute(changed, manifest, tmp_path / "run")


def test_sbert_pins_snapshot_without_transformers_private_metadata(tmp_path, monkeypatch):
    import sys
    from types import SimpleNamespace

    from raptor_bench.indexing import SBERTEncoder

    revision = "a" * 40
    monkeypatch.setitem(
        sys.modules,
        "huggingface_hub",
        SimpleNamespace(snapshot_download=lambda *a, **kw: str(tmp_path / revision)),
    )
    loaded = []

    class Model:
        max_seq_length = 4
        tokenizer = SimpleNamespace(encode=lambda text: text.split())

        def encode(self, texts, **kwargs):
            return np.ones((len(texts), 3))

    def factory(model, revision, device):
        loaded.append(revision)
        return Model()

    monkeypatch.setitem(
        sys.modules, "sentence_transformers", SimpleNamespace(SentenceTransformer=factory)
    )
    encoder = SBERTEncoder("fixture/model", "main", "cpu")
    assert loaded == [revision]
    assert encoder.identity["resolved"] == revision
    assert encoder.encode(["short input"]).shape == (1, 3)
    with pytest.raises(ValueError, match="exceeds"):
        encoder.encode(["this input has more than four words"])


def test_catalog_uses_separate_route_with_current_sdk(tmp_path, monkeypatch):
    seen = []

    def handler(request):
        seen.append(request)
        return httpx.Response(200, json={"data": [{"id": "fixture/model"}]})

    client = api(tmp_path, monkeypatch, handler, Limits())
    client.config.models_url = "https://api.featherless.ai/v1/models"
    try:
        assert client.catalog() == {"data": [{"id": "fixture/model"}]}
        assert seen[0].url.path == "/v1/models"
        assert not (tmp_path / "budget.json").exists()
    finally:
        client.close()


@pytest.mark.parametrize("source", ["defaults", "checked-in"])
def test_direct_featherless_uses_own_key_and_chat_route(tmp_path, monkeypatch, source):
    from raptor_bench.config import load_config

    monkeypatch.setenv("FEATHERLESS_KEY", "synthetic-featherless-key")
    monkeypatch.delenv("PROJECTAAL_API_KEY", raising=False)
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    if source == "checked-in":
        config = load_config(Path(__file__).parents[1] / "configs/featherless.yaml")
        provider = config.reader
        assert config.summarizer is None
        limits = config.limits
    else:
        provider = ProviderConfig(
            base_url="https://api.featherless.ai/v1", model="zai-org/GLM-5.3-Flash"
        )
        limits = Limits()
    requests = []

    def handler(request):
        requests.append(request)
        return httpx.Response(200, json=response())

    client = Gateway(
        provider,
        tmp_path / "cache",
        Budget(tmp_path / "budget.json", limits),
        WordTokenizer(),
        tmp_path / "events.jsonl",
        transport=httpx.MockTransport(handler),
    )
    try:
        with pytest.raises(BudgetExceeded):
            client.complete([{"role": "user", "content": "hello"}], "answer")
        assert not requests
        client.budget = Budget(
            tmp_path / "budget.json",
            Limits(max_calls=1, max_input_tokens=1000, max_output_tokens=1000),
        )
        client.complete([{"role": "user", "content": "hello"}], "answer")
        assert str(requests[0].url) == "https://api.featherless.ai/v1/chat/completions"
        assert requests[0].headers["authorization"] == "Bearer synthetic-featherless-key"
        assert json.loads(requests[0].content)["model"] == "zai-org/GLM-5.3-Flash"
        for file in tmp_path.rglob("*.json*"):
            assert "synthetic-featherless-key" not in file.read_text(encoding="utf-8")
    finally:
        client.close()
