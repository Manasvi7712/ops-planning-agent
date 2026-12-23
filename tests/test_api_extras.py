"""API keys, rate limits, metrics, the Slack command and the eval gate. No language model needed."""

import hashlib
import hmac
import json
import time
from urllib.parse import urlencode

import pytest
from fastapi.testclient import TestClient

import agent.api as api
from agent.loop import run
from evals import compare
from tests.test_agent import STOCK, scripted


@pytest.fixture
def client(db, monkeypatch, tmp_path):
    def fresh_model():
        fake = scripted(*[STOCK, "SKU-001 has 1,500 units."] * 20)
        fake.model = "fake"
        return fake

    monkeypatch.setattr(api, "LLM", fresh_model)
    monkeypatch.setattr(api, "run", lambda q, llm: run(q, scripted(STOCK, "SKU-001 has 1,500 units."), db))
    monkeypatch.setattr(api, "TRACE_FILE", tmp_path / "runs.jsonl")
    for var in ("API_KEYS", "RATE_LIMIT_PER_MIN", "SLACK_SIGNING_SECRET"):
        monkeypatch.delenv(var, raising=False)
    with TestClient(api.app) as c:
        yield c


Q = {"question": "Stock of SKU-001?"}


def test_open_when_no_keys_are_set(client):
    assert client.post("/ask", json=Q).status_code == 200


def test_api_key_is_required_when_configured(client, monkeypatch):
    monkeypatch.setenv("API_KEYS", "k1, k2")
    assert client.post("/ask", json=Q).status_code == 401
    assert client.post("/ask", json=Q, headers={"X-API-Key": "wrong"}).status_code == 401
    assert client.post("/ask", json=Q, headers={"X-API-Key": "k2"}).status_code == 200
    assert client.get("/metrics").status_code == 401
    assert client.get("/health").status_code == 200  # health stays public


def test_rate_limit(client, monkeypatch):
    monkeypatch.setenv("RATE_LIMIT_PER_MIN", "2")
    codes = [client.post("/ask", json=Q).status_code for _ in range(3)]
    assert codes == [200, 200, 429]


def test_metrics_summarise_logged_answers(client):
    assert client.get("/metrics").json()["answers"] == 0
    client.post("/ask", json=Q)
    client.post("/ask", json=Q)
    m = client.get("/metrics").json()
    assert m["answers"] == 2 and m["by_status"] == {"ok": 2} and m["verified_rate"] == 1.0
    assert m["median_seconds"] is not None and m["mean_tokens"] > 0


def test_percentile():
    assert api.percentile([], 0.5) is None
    assert api.percentile([3, 1, 2], 0.5) == 2
    assert api.percentile(list(range(1, 101)), 0.95) == 95


def signed(secret, body, ts=None):
    ts = str(int(ts or time.time()))
    sig = "v0=" + hmac.new(secret.encode(), f"v0:{ts}:".encode() + body, hashlib.sha256).hexdigest()
    return {"X-Slack-Request-Timestamp": ts, "X-Slack-Signature": sig,
            "Content-Type": "application/x-www-form-urlencoded"}


def test_slack_signature_check():
    body = b"text=hi"
    h = signed("s", body)
    ok = api.slack_request_is_valid(body, h["X-Slack-Request-Timestamp"], h["X-Slack-Signature"], "s")
    assert ok
    assert not api.slack_request_is_valid(body, h["X-Slack-Request-Timestamp"], h["X-Slack-Signature"], "other")
    old = signed("s", body, time.time() - 600)
    assert not api.slack_request_is_valid(body, old["X-Slack-Request-Timestamp"], old["X-Slack-Signature"], "s")
    assert not api.slack_request_is_valid(body, "not-a-number", "v0=x", "s")


def test_slack_command_answers_in_the_background(client, monkeypatch):
    posted = []
    monkeypatch.setattr(api.httpx, "post", lambda url, json, timeout: posted.append((url, json)))
    assert client.post("/slack/command", data={"text": "x"}).status_code == 404  # not configured

    monkeypatch.setenv("SLACK_SIGNING_SECRET", "s")
    body = urlencode({"text": "Stock of SKU-001?", "response_url": "https://hooks.slack.com/x"}).encode()
    assert client.post("/slack/command", content=body, headers=signed("wrong", body)).status_code == 401

    r = client.post("/slack/command", content=body, headers=signed("s", body))
    assert r.status_code == 200 and r.json()["response_type"] == "ephemeral"
    assert posted and posted[0][0] == "https://hooks.slack.com/x"
    assert "1,500" in posted[0][1]["text"]

    bad = urlencode({"text": "Stock?", "response_url": "https://evil.example/x"}).encode()
    assert client.post("/slack/command", content=bad, headers=signed("s", bad)).status_code == 400


def write_result(path, correct, wrong, questions=30):
    summary = {"set": "test", "questions": questions, "correct": correct, "wrong": wrong,
               "flagged": questions - correct - wrong}
    path.write_text(json.dumps({"summary": summary, "records": []}))
    return path


def test_eval_gate(tmp_path):
    good = write_result(tmp_path / "test-good.json", 28, 1)
    bad = write_result(tmp_path / "test-bad.json", 17, 9)
    assert compare.main(["--gate", str(good)]) == 0
    assert compare.main(["--gate", str(bad)]) == 1
    assert compare.gate(bad, 0.9, 1) == ["accuracy 57% is below 90%", "9 confident wrong answers (allowed: 1)"]


def test_compare_table_sorts_best_first(tmp_path, capsys):
    write_result(tmp_path / "test-bad.json", 17, 9)
    write_result(tmp_path / "test-good.json", 28, 1)
    compare.main(["--dir", str(tmp_path), "--md"])
    out = capsys.readouterr().out.splitlines()
    assert out[0].startswith("| run") and "test-good" in out[2] and "test-bad" in out[3]


def test_committed_results_pass_the_gate():
    """The reported model must keep meeting the bar; this fails CI if a worse run replaces it."""
    best = compare.RESULTS / "test-qwen3_8b-reasoning-none.json"
    assert compare.gate(best, 0.9, 1) == []
