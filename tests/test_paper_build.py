"""Regression checks for checkpointed paper tree summaries."""

from pathlib import Path


def test_trim_only_an_incomplete_final_sentence(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from paper_build import trim_incomplete_tail

    assert (
        trim_incomplete_tail("The first event is established. The House had—")
        == "The first event is established."
    )
    assert trim_incomplete_tail("The first event is established.” The House had—") == (
        "The first event is established.”"
    )
    assert trim_incomplete_tail("The House had—") is None
    assert trim_incomplete_tail("The event is established.") is None
