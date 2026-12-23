"""HTTP API, a Slack slash command and a one-page demo. Run: uvicorn agent.api:app

Settings (all optional, so the local demo works with none of them):
  API_KEYS              comma-separated keys; when set, /ask and /metrics need an X-API-Key header
  RATE_LIMIT_PER_MIN    requests per key (or per client address) per minute, default 30
  SLACK_SIGNING_SECRET  enables /slack/command and verifies that requests come from Slack
  TRACE_FILE            where each answer is logged, default traces/runs.jsonl
"""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import os
import time
from typing import Optional
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
from fastapi import BackgroundTasks, Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import HTMLResponse
from openai import OpenAIError
from pydantic import BaseModel, Field

from agent.data import DB_PATH, build
from agent.llm import LLM
from agent.loop import run

log = logging.getLogger("ops_agent")
TRACE_FILE = Path(os.environ.get("TRACE_FILE", "traces/runs.jsonl"))


@asynccontextmanager
async def lifespan(app):
    if not DB_PATH.exists():
        build()
    app.state.llm = LLM()
    app.state.hits = defaultdict(deque)
    yield


app = FastAPI(title="Ops Planning Agent", lifespan=lifespan)


class Ask(BaseModel):
    question: str = Field(min_length=3, max_length=500)


def api_keys() -> set[str]:
    return {k.strip() for k in os.environ.get("API_KEYS", "").split(",") if k.strip()}


def client_id(request: Request, x_api_key: Optional[str] = Header(default=None)) -> str:
    """Check the API key (if keys are configured) and apply a per-client rate limit."""
    keys = api_keys()
    if keys and not any(hmac.compare_digest(x_api_key or "", k) for k in keys):
        raise HTTPException(401, "Missing or invalid X-API-Key header.")
    who = f"key:{x_api_key}" if keys else f"ip:{request.client.host if request.client else '?'}"
    limit = int(os.environ.get("RATE_LIMIT_PER_MIN", "30"))
    now, hits = time.monotonic(), request.app.state.hits[who]
    while hits and now - hits[0] > 60:
        hits.popleft()
    if len(hits) >= limit:
        raise HTTPException(429, f"Rate limit is {limit} requests per minute.", {"Retry-After": "60"})
    hits.append(now)
    return who


def answer(question: str) -> dict:
    result = run(question, app.state.llm).to_dict()
    TRACE_FILE.parent.mkdir(parents=True, exist_ok=True)
    with TRACE_FILE.open("a") as f:
        f.write(json.dumps({"time": time.time(), **result}) + "\n")
    return result


@app.get("/health")
def health():
    return {"status": "ok", "model": app.state.llm.model}


@app.post("/ask")
def ask(body: Ask, _: str = Depends(client_id)):
    try:
        return answer(body.question)
    except OpenAIError as exc:
        log.exception("model call failed")
        raise HTTPException(503, "The language model is unavailable.") from exc


def percentile(values: list[float], p: float) -> float | None:
    if not values:
        return None
    values = sorted(values)
    return values[min(len(values) - 1, int(round(p * (len(values) - 1))))]


@app.get("/metrics")
def metrics(_: str = Depends(client_id)):
    """Production view of the logged answers: volume, outcomes, latency and tokens."""
    rows = []
    if TRACE_FILE.exists():
        rows = [json.loads(line) for line in TRACE_FILE.read_text().splitlines() if line.strip()]
    statuses = defaultdict(int)
    for r in rows:
        statuses[r.get("status", "unknown")] += 1
    seconds = [r["seconds"] for r in rows if "seconds" in r]
    tokens = [r["tokens"] for r in rows if "tokens" in r]
    return {
        "answers": len(rows),
        "by_status": dict(statuses),
        "verified_rate": round(statuses["ok"] / len(rows), 3) if rows else None,
        "median_seconds": percentile(seconds, 0.5),
        "p95_seconds": percentile(seconds, 0.95),
        "mean_tokens": round(sum(tokens) / len(tokens)) if tokens else None,
    }


def slack_request_is_valid(body: bytes, timestamp: str, signature: str, secret: str) -> bool:
    """Slack's signing check: HMAC-SHA256 of 'v0:<timestamp>:<body>', within 5 minutes."""
    try:
        if abs(time.time() - int(timestamp)) > 300:
            return False
    except ValueError:
        return False
    base = f"v0:{timestamp}:".encode() + body
    expected = "v0=" + hmac.new(secret.encode(), base, hashlib.sha256).hexdigest()
    return hmac.compare_digest(expected, signature)


def reply_to_slack(response_url: str, question: str) -> None:
    try:
        result = answer(question)
        note = "" if result["status"] == "ok" else f"\n_(status: {result['status']}, please check)_"
        text = f"*Q:* {question}\n{result['answer']}{note}"
    except OpenAIError:
        log.exception("model call failed")
        text = "The language model is unavailable right now. Try again in a minute."
    httpx.post(response_url, json={"response_type": "in_channel", "text": text}, timeout=10)


@app.post("/slack/command")
async def slack_command(request: Request, background: BackgroundTasks):
    """Slack slash command, e.g. /ops Which SKUs will stock out next month?

    Slack needs a reply within 3 seconds, so this acknowledges at once and posts
    the answer to Slack's response_url when the agent finishes.
    """
    secret = os.environ.get("SLACK_SIGNING_SECRET")
    if not secret:
        raise HTTPException(404, "Slack is not configured.")
    body = await request.body()
    if not slack_request_is_valid(body, request.headers.get("X-Slack-Request-Timestamp", ""),
                                  request.headers.get("X-Slack-Signature", ""), secret):
        raise HTTPException(401, "Invalid Slack signature.")
    form = await request.form()
    question, url = str(form.get("text", "")).strip(), str(form.get("response_url", ""))
    if len(question) < 3:
        return {"response_type": "ephemeral", "text": "Ask a planning question, e.g. /ops stock of SKU-001?"}
    if not url.startswith("https://hooks.slack.com/"):
        raise HTTPException(400, "Missing Slack response_url.")
    background.add_task(reply_to_slack, url, question)
    return {"response_type": "ephemeral", "text": f"Working on: {question}"}


@app.get("/", response_class=HTMLResponse)
def home():
    return (Path(__file__).parent / "page.html").read_text(encoding="utf-8")
