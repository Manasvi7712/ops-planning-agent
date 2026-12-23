# Ops Planning Agent

[![tests](https://github.com/Manasvi7712/ops-planning-agent/actions/workflows/tests.yml/badge.svg)](https://github.com/Manasvi7712/ops-planning-agent/actions/workflows/tests.yml)

An LLM agent that answers supply planning questions by choosing its own tools, then checks its numbers before replying. It runs locally with a small open model and needs no API key.

> **What is the chance that SKU-004 runs out in the next 30 days?**
> Calls `stockout_risk(sku="SKU-004", days=30)`, then answers 74.8%.

## How it works

```
question -> model picks a tool -> tool runs -> result goes back to the model
                 ^                                      |
                 +------------ up to 6 steps -----------+
                                                        v
                              number check -> answer, or "not verified"
```

| Tool | What it does |
|---|---|
| `run_sql` | Read-only SQL on stock, demand, suppliers and purchase orders |
| `forecast_demand` | Picks the best of three forecasting models on rolling validation windows |
| `stockout_risk` | Simulates 2,000 futures with uncertain demand and delivery dates |
| `search_policy` | Finds the relevant section of the planning policies (BM25) |

## Design decisions

- **The model chooses tools and never does the math.** Every number comes from SQL or tested Python.
- **SQL is treated as untrusted input.** The database opens read-only, an authorizer allows only reads, slow queries are stopped, and results are capped at 50 rows.
- **Tool errors go back to the model** as messages, so it can correct a bad query.
- **The answer check is code, not a second model.** In [an earlier project](https://github.com/Manasvi7712/rag-hallucination-agent), a small model used as a judge withheld 11 of 14 correct answers. Here, any number, date or ID that no tool returned is sent back once, then flagged.

## Results

The same agent, prompts and tools on 30 questions kept separate from the 10 used for tuning:

| Question type | Llama 3.2 (3B) | Qwen3 (8B) |
|---|---|---|
| SQL facts | 6 of 10 | 9 of 10 |
| Forecast | 2 of 4 | 4 of 4 |
| Stockout risk | 5 of 5 | 5 of 5 |
| Policy | 3 of 5 | 4 of 5 |
| Not in the data (should refuse) | 1 of 6 | 6 of 6 |
| **All** | **17 of 30** | **28 of 30** |
| Wrong answers that looked normal | 9 | 1 |
| Median time | 2.5 s | 5.6 s |

Qwen3 ran with thinking turned off. With thinking on it scored the same 28 of 30 but took 49 s per answer instead of 5.6 s and used 30% more tokens, so thinking stays off.

On a first tuning run it scored below Llama (4 of 10 against 7), because the agent marked correct refusals as unverified and never explained how to look up a product by name. Fixing the agent mattered as much as changing the model.

Llama usually called the right tool (20 of 24 answerable questions) but then answered a nearby question: asked the cost to air-ship a part, it gave the unit cost.

Qwen3's two misses:

- It guessed the wrong SKU id for the turbocharger and returned another part's cost. The number check cannot catch this, because the number is real and only the claim is wrong.
- It said the excess stock rule was not available without searching the policies.

Scoring is strict: naming a supplier by ID instead of by name counts as wrong. An earlier version of the agent was also run on these questions with Llama (16 of 30); the later fixes came from the tuning questions. Every answer behind the table is in `evals/results/`.

## Run it

Install [Ollama](https://ollama.com), then:

```bash
ollama pull qwen3:8b
export MODEL=qwen3:8b REASONING_EFFORT=none
pip install -r requirements.txt
python -m agent "Which purchase orders are late?"
uvicorn agent.api:app          # web page at http://localhost:8000
```

```bash
python -m pytest               # 43 tests, no model needed
python -m evals.run test       # reproduces one column of the table above
python -m evals.compare        # compares every saved run
python -m evals.compare --gate evals/results/test-qwen3_8b-reasoning-none.json   # fails below 90% or >1 wrong
```

The gate is for CI: run it after an eval so a model, prompt or tool change that lowers quality fails the build. A test also checks that the reported run still meets the bar.

## Use it from other systems

| Endpoint | What it does |
|---|---|
| `POST /ask` | `{"question": "..."}` returns the answer, its status (`ok`, `not_available`, `unverified`, `gave_up`), the tool steps, time and tokens |
| `GET /metrics` | answers logged so far: count by status, share verified, median and p95 time, mean tokens |
| `POST /slack/command` | a Slack slash command such as `/ops Which purchase orders are late?`; replies at once, then posts the answer in the channel |
| `GET /health` | model name, for uptime checks |

Optional settings:

- `API_KEYS=key1,key2` requires an `X-API-Key` header on `/ask` and `/metrics`.
- `RATE_LIMIT_PER_MIN` (default 30) limits requests per key, or per address when no keys are set.
- `SLACK_SIGNING_SECRET` turns on the Slack endpoint. Each request's signature and timestamp are checked, and answers go only to Slack's own reply address.


To use a hosted model, set `PROVIDER=groq` or `PROVIDER=openai` with its API key, and `MODEL` to pick the model.

## Limitations

- All data is synthetic: 8 SKUs, 4 suppliers and one year of demand.
- 30 questions is a small test set, so a few answers move the score noticeably.
- The Dockerfile has not been tested yet.
- API keys and the rate limit are kept in memory on one server; several servers would need a shared store such as Redis.
- The Slack command has been tested with signed test requests, not yet in a real Slack workspace.
