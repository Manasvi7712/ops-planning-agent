"""Ask one question from the command line: python -m agent "question" """

import sys

from agent.data import DB_PATH, build
from agent.llm import LLM
from agent.loop import run

if len(sys.argv) != 2:
    sys.exit('usage: python -m agent "your question"')
if not DB_PATH.exists():
    build()
result = run(sys.argv[1], LLM())
for step in result.steps:
    print(f"  [{step['tool']}] {step['arguments']}")
print(f"\n{result.answer}\n({result.status}, {result.seconds}s)")
