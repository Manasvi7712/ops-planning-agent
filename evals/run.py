"""Score the agent on a question set: python -m evals.run test

dev.jsonl is for changing prompts and tools. test.jsonl is for reporting only.
Expected values are computed from the database when the eval runs. An answer is
correct only if it holds the expected value and the agent did not flag it.
"""

import json
import os
import sys
from pathlib import Path

from agent.data import build
from agent.grounding import numbers
from agent.llm import LLM
from agent.loop import run
from agent.tools import TOOLS, run_sql

HERE = Path(__file__).parent


def expected(row, db):
    if "contains" in row:
        return row["contains"]
    if "sql" in row:
        return [run_sql(row["sql"], db)["rows"][0][0]]
    return [TOOLS[row["tool"]](**row["args"], db_path=db)[row["field"]]]


def has_value(answer: str, value) -> bool:
    if isinstance(value, str):
        return value.lower() in answer.lower()
    return any(abs(n - value) <= max(0.005 * abs(value), 1e-9) for n in numbers(answer))


def grade(row, result, db) -> str:
    """correct | wrong (looks fine but is not) | flagged (agent did not vouch for it)"""
    if row.get("unavailable"):
        return {"not_available": "correct", "ok": "wrong"}.get(result.status, "flagged")
    if result.status != "ok":
        return "flagged"
    return "correct" if all(has_value(result.answer, v) for v in expected(row, db)) else "wrong"


def main(name):
    db, llm = build(), LLM()
    rows = [json.loads(line) for line in (HERE / f"{name}.jsonl").read_text().splitlines()]
    records, groups = [], {}
    for row in rows:
        result = run(row["question"], llm, db)
        outcome = grade(row, result, db)
        group = "unanswerable" if row.get("unavailable") else row["tool"]
        groups.setdefault(group, []).append(outcome)
        want = None if row.get("unavailable") else expected(row, db)
        records.append({"outcome": outcome, "group": group, "expected": want, **result.to_dict()})
        print(f"{outcome:8} {group:15} {row['question'][:62]}", flush=True)

    summary = {"model": llm.model, "set": name, "questions": len(rows)}
    for key in ("correct", "wrong", "flagged"):
        summary[key] = sum(o.count(key) for o in groups.values())
    summary["by_group"] = {g: f"{o.count('correct')}/{len(o)}" for g, o in groups.items()}
    answerable = [r for r in records if r["group"] != "unanswerable"]
    summary["right_tool_used"] = (
        f"{sum(any(s['tool'] == r['group'] for s in r['steps']) for r in answerable)}/{len(answerable)}")
    seconds = sorted(r["seconds"] for r in records)
    summary["median_seconds"] = seconds[len(seconds) // 2]
    summary["mean_tokens"] = round(sum(r["tokens"] for r in records) / len(records))

    label = llm.model.replace("/", "_").replace(":", "_")
    if effort := os.environ.get("REASONING_EFFORT"):
        label += f"-reasoning-{effort}"
    out = HERE / "results" / f"{name}-{label}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps({"summary": summary, "records": records}, indent=1))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "dev")
