"""Check that every number in an answer came from a tool result.

This is plain code, not a second model call. In an earlier project a small
model used as a judge rejected most correct answers, so this check only covers
what can be verified exactly: numbers. It does not catch a right number
attached to the wrong claim.
"""

import re

_ID = re.compile(r"\b(?:SKU|SUP|PO)-\d+\b", re.IGNORECASE)
_DATE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")
_LIST_MARKER = re.compile(r"^\s*\d+[.)]\s", re.MULTILINE)
_NUMBER = re.compile(r"(?<![\w.])-?\d[\d,]*(?:\.\d+)?")


def numbers(text: str) -> list:
    text = _LIST_MARKER.sub(" ", _DATE.sub(" ", _ID.sub(" ", text)))
    return [float(n.replace(",", "")) for n in _NUMBER.findall(text)]


def _matches(value, source):
    """Equal after rounding the source to the precision used in the answer."""
    decimals = len(f"{value:g}".split(".")[1]) if "." in f"{value:g}" else 0
    return any(abs(round(s, decimals) - value) < 1e-9 for s in (source, source * 100))


def ungrounded(answer: str, evidence: str) -> list:
    """Return the ids, dates and numbers in the answer that the evidence lacks."""
    known = numbers(evidence)
    missing = [n for n in numbers(answer) if not any(_matches(n, k) for k in known)]
    upper = evidence.upper()
    missing += [t for t in _ID.findall(answer) + _DATE.findall(answer) if t.upper() not in upper]
    return missing
