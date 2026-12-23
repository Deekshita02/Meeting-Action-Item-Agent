"""Reviewer failure tests. No API key or network needed: pytest -q"""
from types import SimpleNamespace

import pytest

import graph_agent
import graph_agent_fast
from agent import RunResult

ITEMS = [{"task": "Send deck", "owner": "Nobody", "deadline": None, "confidence": 0.9}]


def run(monkeypatch, *replies):
    """Fake the extractor and feed the reviewer one reply per call."""
    queue = list(replies)

    def review(*args, **kwargs):
        reply = queue.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return SimpleNamespace(text=reply)

    monkeypatch.setattr(graph_agent, "_get_client", lambda: None)
    monkeypatch.setattr(graph_agent, "_generate_with_backoff", review)
    monkeypatch.setattr(graph_agent, "_extract_with_backoff",
                        lambda *a: RunResult(success=True, action_items=ITEMS))
    return graph_agent_fast.extract_with_review_fast("Raj: I'll send the deck.")


@pytest.mark.parametrize("reply", [
    TimeoutError("timed out"), RuntimeError("429"), "", "not json", "[]", "{}",
    '{"issues": []}', '{"approved": false, "issues": [{"type": "OTHER"}]}',
])
def test_broken_reviewer_is_not_approval(monkeypatch, reply):
    result = run(monkeypatch, reply)
    assert result.review_status == "not_reviewed"
    assert result.action_items == ITEMS
    assert result.review_rounds == 1


def test_clean_verdict_passes(monkeypatch):
    assert run(monkeypatch, '{"approved": true, "issues": []}').review_status == "passed"


def test_failure_after_a_flag(monkeypatch):
    flag = '{"approved": false, "issues": [{"type": "UNGROUNDED_OWNER"}]}'
    result = run(monkeypatch, flag, TimeoutError())
    assert result.review_status == "not_reviewed"
