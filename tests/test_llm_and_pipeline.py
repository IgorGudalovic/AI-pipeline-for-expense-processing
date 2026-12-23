"""Tests for retry behaviour and duplicate detection (network is mocked)."""
import json
from pathlib import Path

import requests

from expense_pipeline import llm
from expense_pipeline.llm import GeminiClient
from expense_pipeline.loader import Claim, load_document
from expense_pipeline.pipeline import find_duplicates

DOCS = Path(__file__).resolve().parent.parent / "data" / "documents"


class FakeResp:
    def __init__(self, status, payload=None, text=""):
        self.status_code = status
        self._payload = payload
        self.text = text or json.dumps(payload or {})
        self.headers = {}

    def json(self):
        return self._payload


def ok_payload(obj):
    return {"candidates": [{"content": {"parts": [{"text": json.dumps(obj)}]}}]}


def test_retries_on_429_and_503_then_succeeds(monkeypatch):
    monkeypatch.setattr(llm.time, "sleep", lambda s: None)
    responses = [
        FakeResp(429, text='{"error": {"details": [{"retryDelay": "1s"}]}}'),
        requests.ConnectionError("boom"),
        FakeResp(503),
        FakeResp(200, ok_payload({"a": 1})),
    ]
    client = GeminiClient("k", "m", rpm=100)

    def fake_post(*a, **kw):
        r = responses.pop(0)
        if isinstance(r, Exception):
            raise r
        return r

    monkeypatch.setattr(client.session, "post", fake_post)
    assert client.generate_json("s", "u", {}) == {"a": 1}
    assert not responses


def test_duplicate_detection_on_real_documents():
    claims = [
        Claim("8", "Ana", "", 18, "", "document_391.pdf"),
        Claim("23", "Ana", "", 18, "", "document_479.pdf"),
        Claim("6", "Jelena", "", 25, "", "document_312.pdf"),
    ]
    docs = {c.document: load_document(DOCS / c.document) for c in claims}
    dupes = find_duplicates(claims, docs)
    assert dupes == {"8": ["23"], "23": ["8"]}


def test_daily_quota_stops_immediately(monkeypatch):
    import pytest
    from expense_pipeline.llm import QuotaExhausted

    calls = []
    client = GeminiClient("k", "m", rpm=100)
    body = '{"error": {"details": [{"quotaId": "GenerateRequestsPerDayPerProjectPerModel-FreeTier"}]}}'
    monkeypatch.setattr(client.session, "post", lambda *a, **kw: calls.append(1) or FakeResp(429, text=body))
    with pytest.raises(QuotaExhausted):
        client.generate_json("s", "u", {})
    assert len(calls) == 1


def test_parse_total_from_real_pdfs():
    from expense_pipeline.loader import parse_total
    assert parse_total(load_document(DOCS / "document_894.pdf").text) == 140.0
    assert parse_total(load_document(DOCS / "document_241.pdf").text) == -12.0
    assert parse_total("no total here") is None
