"""Compare saved eval runs, and fail a run that falls below a quality bar.

    python -m evals.compare                      # table of every run in evals/results
    python -m evals.compare --set test --md      # Markdown table for the README
    python -m evals.compare --gate evals/results/test-qwen3_8b-reasoning-none.json --min-correct 0.9

The gate exits non-zero when accuracy is below --min-correct or any answer is
"wrong" (a confident wrong number) above --max-wrong. Use it in CI after an
eval run so a model, prompt or tool change cannot quietly lower quality.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

RESULTS = Path(__file__).parent / "results"
COLUMNS = ["run", "correct", "wrong", "flagged", "right tool", "median s", "mean tokens"]


def load(path: Path) -> dict:
    s = json.loads(path.read_text())["summary"]
    return {
        "run": path.stem,
        "set": s["set"],
        "questions": s["questions"],
        "correct": s["correct"],
        "wrong": s["wrong"],
        "flagged": s["flagged"],
        "right tool": s.get("right_tool_used", "-"),
        "median s": s.get("median_seconds", "-"),
        "mean tokens": s.get("mean_tokens", "-"),
    }


def table(rows: list[dict], markdown: bool) -> str:
    cells = [[str(r[c]) if c != "correct" else f"{r['correct']}/{r['questions']}" for c in COLUMNS]
             for r in rows]
    if markdown:
        lines = ["| " + " | ".join(COLUMNS) + " |", "|" + "---|" * len(COLUMNS)]
        return "\n".join(lines + ["| " + " | ".join(c) + " |" for c in cells])
    widths = [max(len(h), *(len(c[i]) for c in cells)) for i, h in enumerate(COLUMNS)]
    fmt = "  ".join(f"{{:{w}}}" for w in widths)
    return "\n".join([fmt.format(*COLUMNS)] + [fmt.format(*c) for c in cells])


def gate(path: Path, min_correct: float, max_wrong: int) -> list[str]:
    r = load(path)
    problems = []
    accuracy = r["correct"] / r["questions"]
    if accuracy < min_correct:
        problems.append(f"accuracy {accuracy:.0%} is below {min_correct:.0%}")
    if r["wrong"] > max_wrong:
        problems.append(f"{r['wrong']} confident wrong answers (allowed: {max_wrong})")
    return problems


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--set", help="only runs on this question set (dev or test)")
    p.add_argument("--md", action="store_true", help="print a Markdown table")
    p.add_argument("--gate", type=Path, help="results file to check against the bar")
    p.add_argument("--min-correct", type=float, default=0.9)
    p.add_argument("--max-wrong", type=int, default=1)
    p.add_argument("--dir", type=Path, default=RESULTS)
    a = p.parse_args(argv)

    if a.gate:
        problems = gate(a.gate, a.min_correct, a.max_wrong)
        for msg in problems:
            print(f"FAIL {a.gate.name}: {msg}")
        if not problems:
            print(f"PASS {a.gate.name}")
        return 1 if problems else 0

    rows = [load(f) for f in sorted(a.dir.glob("*.json"))]
    rows = [r for r in rows if not a.set or r["set"] == a.set]
    rows.sort(key=lambda r: (-r["correct"] / r["questions"], r["wrong"]))
    print(table(rows, a.md) if rows else "No results yet. Run: python -m evals.run test")
    return 0


if __name__ == "__main__":
    sys.exit(main())
