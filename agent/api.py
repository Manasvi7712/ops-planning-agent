"""HTTP API and a one-page demo. Run: uvicorn agent.api:app"""

import json
import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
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
    yield


app = FastAPI(title="Ops Planning Agent", lifespan=lifespan)


class Ask(BaseModel):
    question: str = Field(min_length=3, max_length=500)


@app.get("/health")
def health():
    return {"status": "ok", "model": app.state.llm.model}


@app.post("/ask")
def ask(body: Ask):
    try:
        result = run(body.question, app.state.llm).to_dict()
    except OpenAIError as exc:
        log.exception("model call failed")
        raise HTTPException(503, "The language model is unavailable.") from exc
    TRACE_FILE.parent.mkdir(parents=True, exist_ok=True)
    with TRACE_FILE.open("a") as f:
        f.write(json.dumps(result) + "\n")
    return result


@app.get("/", response_class=HTMLResponse)
def home():
    return (Path(__file__).parent / "page.html").read_text(encoding="utf-8")
