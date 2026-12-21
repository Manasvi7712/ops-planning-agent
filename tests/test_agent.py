"""Tests that need no language model: the model is replaced by a script."""

import json
from types import SimpleNamespace as NS

import pytest

from agent.data import build
from agent.grounding import ungrounded
from agent.loop import run
from agent.tools import call_tool, forecast_demand, run_sql, search_policy, stockout_risk


@pytest.fixture(scope="session")
def db(tmp_path_factory):
    return build(tmp_path_factory.mktemp("db") / "ops.db")


def scripted(*turns):
    """A fake model. A tuple is a tool call, a string is a final answer."""
    turns = iter(turns)
    seen = []

    def llm(messages, tools=None):
        seen.append(list(messages))
        turn = next(turns)
        calls = None
        if isinstance(turn, tuple):
            args = turn[1] if isinstance(turn[1], str) else json.dumps(turn[1])
            calls = [NS(id="c1", function=NS(name=turn[0], arguments=args))]
        return NS(content=None if calls else turn, tool_calls=calls), NS(total_tokens=10)

    llm.seen = seen
    return llm


STOCK = ("run_sql", {"query": "SELECT on_hand FROM inventory WHERE sku='SKU-001'"})


@pytest.mark.parametrize("query", [
    "DROP TABLE skus", "DELETE FROM skus", "UPDATE inventory SET on_hand = 0",
    "INSERT INTO inventory VALUES ('X', 1)", "ATTACH DATABASE 'x.db' AS x",
    "PRAGMA table_info(skus)", "SELECT 1; DROP TABLE skus",
])
def test_sql_tool_cannot_change_or_escape_the_database(db, query):
    assert "error" in call_tool("run_sql", json.dumps({"query": query}), db)
    assert run_sql("SELECT count(*) FROM skus", db)["rows"] == [(8,)]


def test_slow_query_is_stopped(db):
    query = "SELECT count(*) FROM demand a, demand b, demand c"
    assert "interrupted" in call_tool("run_sql", json.dumps({"query": query}), db)["error"]


def test_large_results_are_truncated(db):
    result = run_sql("SELECT * FROM demand", db)
    assert len(result["rows"]) == 50 and result["truncated"]


@pytest.mark.parametrize("name,args", [
    ("no_such_tool", "{}"), ("run_sql", "not json"), ("run_sql", "[]"), ("run_sql", "{}"),
    ("forecast_demand", '{"sku": "SKU-999", "days": 7}'),
    ("forecast_demand", '{"sku": "SKU-001", "days": 5000}'),
    ("forecast_demand", '{"sku": "SKU-001", "days": "soon"}'),
])
def test_bad_tool_calls_return_an_error_not_a_crash(db, name, args):
    assert "error" in call_tool(name, args, db)


def test_forecast_scales_with_horizon(db):
    week, month = (forecast_demand("SKU-001", d, db)["total_units"] for d in (7, 28))
    assert month == pytest.approx(4 * week, rel=0.01)


def test_stockout_risk_grows_with_horizon(db):
    risks = [stockout_risk("SKU-004", d, db)["stockout_probability_pct"] for d in (5, 15, 30)]
    assert risks == sorted(risks) and risks[0] < risks[-1]


def test_reorder_point_does_not_depend_on_the_horizon(db):
    assert len({stockout_risk("SKU-002", d, db)["reorder_point"] for d in (10, 30, 90)}) == 1


def test_policy_search_finds_the_right_section():
    top = search_policy("Who approves a large purchase order?")["passages"][0]["text"]
    assert top.startswith("## Order approval")


@pytest.mark.parametrize("answer,evidence,missing", [
    ("We have 1,500 units.", '{"rows": [[1500]]}', []),
    ("We have 1,600 units.", '{"rows": [[1500]]}', [1600.0]),
    ("The rate is 84%.", '{"rows": [[0.84]]}', []),
    ("About 74.8% for SKU-004.", '{"sku": "SKU-004", "p": 74.8}', []),
    ("Order SKU-009.", '{"sku": "SKU-004"}', ["SKU-009"]),
    ("1. First\n2. Second", "{}", []),
])
def test_grounding(answer, evidence, missing):
    assert ungrounded(answer, evidence) == missing


def test_agent_answers_from_a_tool_result(db):
    result = run("Stock of SKU-001?", scripted(STOCK, "SKU-001 has 1,500 units."), db)
    assert (result.status, len(result.steps), result.tokens) == ("ok", 1, 20)


def test_agent_can_recover_from_a_failed_query(db):
    llm = scripted(("run_sql", {"query": "SELECT stock FROM inventory"}), STOCK, "1500 units.")
    assert run("Stock of SKU-001?", llm, db).status == "ok"
    assert "no such column" in llm.seen[1][-1]["content"]


def test_invented_number_is_sent_back_once_then_flagged(db):
    llm = scripted(STOCK, "It has 9,999 units.", "It has 9,999 units.")
    result = run("Stock of SKU-001?", llm, db)
    assert result.status == "unverified" and result.ungrounded == [9999.0]
    assert "9999" in llm.seen[-1][-1]["content"]


def test_answer_without_a_tool_is_not_trusted(db):
    assert run("Stock of SKU-001?", scripted("Plenty.", "Plenty."), db).status == "unverified"


def test_refusal_is_challenged_once_then_accepted(db):
    llm = scripted("NOT AVAILABLE", "NOT AVAILABLE")
    assert run("Warranty on SKU-001?", llm, db).status == "not_available"
    assert len(llm.seen) == 2


def test_agent_stops_after_max_steps(db):
    assert run("Stock?", scripted(*[STOCK] * 3), db, max_steps=3).status == "gave_up"


def test_api(db, monkeypatch, tmp_path):
    from fastapi.testclient import TestClient

    import agent.api as api

    fake = scripted(STOCK, "SKU-001 has 1,500 units.")
    fake.model = "fake"
    monkeypatch.setattr(api, "LLM", lambda: fake)
    monkeypatch.setattr(api, "run", lambda q, llm: run(q, llm, db))
    monkeypatch.setattr(api, "TRACE_FILE", tmp_path / "runs.jsonl")
    with TestClient(api.app) as client:
        assert client.get("/health").json()["status"] == "ok"
        assert client.post("/ask", json={"question": ""}).status_code == 422
        assert client.post("/ask", json={"question": "Stock of SKU-001?"}).json()["status"] == "ok"
        assert "Ops Planning Agent" in client.get("/").text
    assert len((tmp_path / "runs.jsonl").read_text().splitlines()) == 1
