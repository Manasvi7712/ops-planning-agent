"""The four tools the agent can call. Each takes plain arguments and returns a dict.

The model decides which tool to use, but it never does arithmetic on demand or
stock itself: every number comes from SQL or from the code below.
"""

import json
import math
import re
import sqlite3
import time
from collections import Counter
from pathlib import Path

import numpy as np

from agent.data import DB_PATH

MAX_ROWS = 50
SQL_TIMEOUT_S = 2.0
DOCS_DIR = Path(__file__).resolve().parent.parent / "docs"


class ToolError(ValueError):
    """A problem the model can fix, so the message is sent back to it."""


# ------------------------------------------------------------------ SQL

_READ_ONLY = {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION}


def _connect(db_path):
    """Open the database so that writing to it is impossible.

    mode=ro blocks writes at the file level. The authorizer also refuses every
    statement type except reads, including ATTACH and PRAGMA. The progress
    handler stops queries that run too long.
    """
    con = sqlite3.connect(f"{Path(db_path).resolve().as_uri()}?mode=ro", uri=True)
    con.set_authorizer(
        lambda action, *_: sqlite3.SQLITE_OK if action in _READ_ONLY else sqlite3.SQLITE_DENY
    )
    deadline = time.monotonic() + SQL_TIMEOUT_S
    con.set_progress_handler(lambda: time.monotonic() > deadline, 10_000)
    return con


def run_sql(query: str, db_path=DB_PATH) -> dict:
    con = _connect(db_path)
    try:
        cur = con.execute(query)
        rows = cur.fetchmany(MAX_ROWS + 1)
        columns = [c[0] for c in cur.description or []]
    except (sqlite3.Error, sqlite3.Warning) as exc:
        raise ToolError(f"SQL error: {exc}") from exc
    finally:
        con.close()
    result = {"columns": columns, "rows": rows[:MAX_ROWS], "truncated": len(rows) > MAX_ROWS}
    if not rows:
        result["note"] = ("No rows matched. Try LIKE '%word%' before concluding "
                          "the data does not exist.")
    return result


# ------------------------------------------------------------- forecasting


def _demand(sku: str, db_path) -> np.ndarray:
    con = _connect(db_path)
    rows = con.execute("SELECT units FROM demand WHERE sku = ? ORDER BY date", (sku,)).fetchall()
    con.close()
    if not rows:
        raise ToolError(f"unknown sku '{sku}'. SKUs look like SKU-001.")
    return np.array([r[0] for r in rows], dtype=float)


def _seasonal_naive(y, days):
    return np.resize(y[-7:], days)


def _weekday_average(y, days, weeks=8):
    return np.resize(y[-7 * weeks:].reshape(weeks, 7).mean(axis=0), days)


def _smoothed_level(y, days, alpha=0.3):
    """Weekday pattern scaled by an exponentially smoothed weekly level."""
    weekly = y[len(y) % 7:].reshape(-1, 7).sum(axis=1)
    level = weekly[0]
    for w in weekly[1:]:
        level = alpha * w + (1 - alpha) * level
    shape = _weekday_average(y, 7)
    return np.resize(shape * level / shape.sum(), days)


MODELS = {
    "seasonal_naive": _seasonal_naive,
    "weekday_average": _weekday_average,
    "smoothed_level": _smoothed_level,
}


def _pick_model(y, window=28, folds=3):
    """Choose the model with the lowest error on rolling validation windows."""
    scores = {}
    for name, fn in MODELS.items():
        err = units = 0.0
        for k in range(folds, 0, -1):
            end = len(y) - (k - 1) * window
            train, test = y[: end - window], y[end - window : end]
            err += np.abs(test - fn(train, window)).sum()
            units += test.sum()
        scores[name] = err / units
    best = min(scores, key=scores.get)
    return best, scores[best]


def forecast_demand(sku: str, days: int = 28, db_path=DB_PATH) -> dict:
    days = _int(days, "days", 1, 90)
    y = _demand(sku, db_path)
    model, wape = _pick_model(y)
    forecast = MODELS[model](y, days)
    return {
        "sku": sku, "days": days,
        "total_units": int(round(forecast.sum())),
        "average_units_per_day": round(float(forecast.mean()), 1),
        "model": model,
        "validation_error_pct": round(100 * wape, 1),
    }


# --------------------------------------------------------------- stockouts


def stockout_risk(sku: str, days: int = 30, db_path=DB_PATH, runs: int = 2000) -> dict:
    """Simulate stock day by day with uncertain demand and uncertain delivery dates."""
    days = _int(days, "days", 1, 90)
    y = _demand(sku, db_path)
    con = _connect(db_path)
    on_hand, lead, lead_sd = con.execute(
        "SELECT on_hand, lead_time_mean_days, lead_time_sd_days FROM inventory "
        "JOIN skus USING (sku) JOIN suppliers USING (supplier_id) WHERE sku = ?", (sku,)
    ).fetchone()
    orders = con.execute(
        "SELECT quantity, julianday(due_date) - julianday((SELECT max(date) FROM demand)) "
        "FROM purchase_orders WHERE sku = ? AND status = 'open'", (sku,)
    ).fetchall()
    con.close()

    rng = np.random.default_rng(0)
    model, _ = _pick_model(y)
    mean = MODELS[model](y, days)
    noise_sd = float((y[-56:] - _weekday_average(y[:-56], 56)).std())
    demand = np.clip(rng.normal(mean, noise_sd, (runs, days)), 0, None)

    arrivals = np.zeros((runs, days))
    for quantity, due_in in orders:
        day = np.maximum(1, np.rint(rng.normal(due_in, lead_sd, runs))).astype(int) - 1
        lands = day < days
        arrivals[np.flatnonzero(lands), day[lands]] += quantity
    position = on_hand + (arrivals - demand).cumsum(axis=1)

    daily = float(MODELS[model](y, 28).mean())  # whole weeks, so it does not vary with `days`
    safety = 1.65 * math.sqrt(lead * noise_sd**2 + daily**2 * lead_sd**2)
    return {
        "sku": sku, "days": days, "on_hand": on_hand,
        "open_order_units": int(sum(q for q, _ in orders)),
        "days_of_cover": round(on_hand / daily, 1),
        "stockout_probability_pct": round(100 * float((position < 0).any(axis=1).mean()), 1),
        "safety_stock": int(round(safety)),
        "reorder_point": int(round(daily * lead + safety)),
    }


# ------------------------------------------------------------------ policy


_STOPWORDS = set("a an and are be by can do does for how in is it must of on or the to we when "
                 "what which who with".split())


def _tokens(text):
    """Lowercase words cut to five letters, so 'approves' and 'approval' match."""
    return [w[:5] for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in _STOPWORDS]


def search_policy(query: str, k: int = 2, docs_dir=DOCS_DIR) -> dict:
    """Rank policy sections with BM25."""
    sections = []
    for path in sorted(Path(docs_dir).glob("*.md")):
        for part in re.split(r"\n(?=## )", path.read_text(encoding="utf-8"))[1:]:
            sections.append((path.name, part.strip()))
    docs = [Counter(_tokens(text)) for _, text in sections]
    avg = sum(sum(d.values()) for d in docs) / len(docs)

    def score(doc):
        total = 0.0
        for term in set(_tokens(query)):
            n = sum(term in d for d in docs)
            if doc[term]:
                idf = math.log(1 + (len(docs) - n + 0.5) / (n + 0.5))
                tf = doc[term]
                total += idf * tf * 2.5 / (tf + 1.5 * (0.25 + 0.75 * sum(doc.values()) / avg))
        return total

    ranked = sorted(((score(d), s) for d, s in zip(docs, sections)), key=lambda x: -x[0])
    hits = [{"source": s[0], "text": s[1]} for value, s in ranked[:k] if value > 0]
    return {"passages": hits}


# ---------------------------------------------------------------- registry


def _int(value, name, low, high):
    try:
        value = int(value)
    except (TypeError, ValueError):
        raise ToolError(f"{name} must be a whole number") from None
    if not low <= value <= high:
        raise ToolError(f"{name} must be between {low} and {high}")
    return value


def _spec(name, description, required, **properties):
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "properties": properties, "required": required}}}


_SKU = {"type": "string", "description": "SKU id such as SKU-001"}
_DAYS = {"type": "integer", "description": "Days ahead, 1 to 90"}
SPECS = [
    _spec("run_sql", "Run one read-only SQLite SELECT. Use for facts about stock, past demand, "
          "costs, suppliers and purchase orders.", ["query"], query={"type": "string"}),
    _spec("forecast_demand", "Forecast future demand for one SKU.", ["sku", "days"],
          sku=_SKU, days=_DAYS),
    _spec("stockout_risk", "For one SKU: probability of running out, days of cover, safety stock "
          "and reorder point.", ["sku", "days"], sku=_SKU, days=_DAYS),
    _spec("search_policy", "Search company planning policies: rules, approvals, targets, "
          "thresholds.", ["query"], query={"type": "string"}),
]
TOOLS = {"run_sql": run_sql, "forecast_demand": forecast_demand,
         "stockout_risk": stockout_risk, "search_policy": search_policy}


def call_tool(name: str, raw_args: str, db_path=DB_PATH) -> dict:
    """Run a tool requested by the model. Mistakes come back as {"error": ...}."""
    if name not in TOOLS:
        return {"error": f"unknown tool '{name}'. Available: {', '.join(TOOLS)}"}
    try:
        args = json.loads(raw_args or "{}")
        if not isinstance(args, dict):
            raise ToolError("arguments must be a JSON object")
        spec = next(s["function"]["parameters"] for s in SPECS if s["function"]["name"] == name)
        missing = [p for p in spec["required"] if p not in args]
        if missing:
            raise ToolError(f"missing arguments: {', '.join(missing)}")
        args = {k: v for k, v in args.items() if k in spec["properties"]}
        if name != "search_policy":
            args["db_path"] = db_path
        return TOOLS[name](**args)
    except json.JSONDecodeError as exc:
        return {"error": f"arguments were not valid JSON: {exc}"}
    except ToolError as exc:
        return {"error": str(exc)}
