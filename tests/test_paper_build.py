"""Regression checks for checkpointed paper tree summaries."""

from pathlib import Path


def test_trim_only_an_incomplete_final_sentence(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from paper_build import trim_to_embeddable_sentence

    assert (
        trim_to_embeddable_sentence(
            "The first event is established. The House had—", lambda _: True
        )
        == "The first event is established."
    )
    assert trim_to_embeddable_sentence(
        "The first event is established.” The House had—", lambda _: True
    ) == ("The first event is established.”")
    assert trim_to_embeddable_sentence("The House had—", lambda _: True) is None
    assert trim_to_embeddable_sentence("The event is established.", lambda _: True) is None


def test_trim_complete_but_overlong_summary(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from paper_build import trim_to_embeddable_sentence

    text = "The first event is established. The second event is much longer."
    assert trim_to_embeddable_sentence(text, lambda value: len(value.split()) <= 5) == (
        "The first event is established."
    )
