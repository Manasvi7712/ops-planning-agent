"""The agent loop: the model picks tools until it can answer, then the answer is checked."""

import json
import time
from dataclasses import asdict, dataclass, field

from agent.data import DB_PATH, SCHEMA, TODAY
from agent.grounding import ungrounded
from agent.tools import SPECS, call_tool

MAX_STEPS = 6
NOT_AVAILABLE = "NOT AVAILABLE"

SYSTEM = f"""You are a supply planning assistant. Today is {TODAY.isoformat()}.

Always call a tool before answering. Choose the tool like this:
- run_sql: facts already recorded (stock, past demand, cost, suppliers, purchase orders)
- forecast_demand: how much will be needed in the future
- stockout_risk: chance of running out, days of cover, safety stock, reorder point
- search_policy: company rules, such as who approves, how often, when it is allowed, targets and limits

SQLite tables:
{SCHEMA}
SKU ids look like SKU-001 and supplier ids like SUP-1. Find a product by its description or a
supplier by its name; never guess an id.
Purchase order status is 'open', 'late' or 'received'.

Let SQL do all arithmetic. If a tool returns an error, fix the call and try again.
Answer in one or two sentences using only numbers from the tool results.
Never answer with a different fact from the one asked for. If no table, tool or policy covers the
question, reply exactly: {NOT_AVAILABLE}. Search the policies before concluding that a rule does not exist."""


@dataclass
class Result:
    question: str
    answer: str = ""
    status: str = "ok"  # ok | not_available | unverified | gave_up
    ungrounded: list = field(default_factory=list)
    steps: list = field(default_factory=list)
    tokens: int = 0
    seconds: float = 0.0

    def to_dict(self):
        return asdict(self)


def run(question: str, llm, db_path=DB_PATH, max_steps: int = MAX_STEPS) -> Result:
    """Answer one question. `llm(messages, tools)` returns (message, usage)."""
    result = Result(question)
    started = time.monotonic()
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": question}]
    evidence = question
    retried = False

    for _ in range(max_steps):
        message, usage = llm(messages, SPECS)
        result.tokens += getattr(usage, "total_tokens", 0) or 0

        if message.tool_calls:
            messages.append({"role": "assistant", "content": message.content or "", "tool_calls": [
                {"id": c.id, "type": "function",
                 "function": {"name": c.function.name, "arguments": c.function.arguments}}
                for c in message.tool_calls]})
            for call in message.tool_calls:
                output = call_tool(call.function.name, call.function.arguments, db_path)
                text = json.dumps(output)
                if "error" not in output:
                    evidence += "\n" + text
                result.steps.append({"tool": call.function.name,
                                     "arguments": call.function.arguments, "output": output})
                messages.append({"role": "tool", "tool_call_id": call.id, "content": text})
            continue

        result.answer = (message.content or "").strip()
        used_tool = any("error" not in s["output"] for s in result.steps)
        # A refusal is accepted once a tool was tried, or if the model repeats it when challenged
        if (used_tool or retried) and NOT_AVAILABLE in result.answer.upper():
            result.status = "not_available"
            break
        result.ungrounded = ungrounded(result.answer, evidence)
        if used_tool and result.answer and not result.ungrounded:
            result.status = "ok"
            break
        result.status = "unverified"
        if retried:
            break
        retried = True
        problem = (f"These values are not in any tool result: {result.ungrounded}."
                   if used_tool else "You have not called a tool successfully yet.")
        messages += [{"role": "assistant", "content": result.answer},
                     {"role": "user", "content": f"{problem} Call a tool to get the facts, "
                      f"then answer again. If they do not exist, reply {NOT_AVAILABLE}."}]
    else:
        result.status = "gave_up"

    result.seconds = round(time.monotonic() - started, 2)
    return result
