"""Checks that the numbers in an answer come from executed queries."""

import re
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .tools import Attempt

NUMBER = re.compile(r"(?<![\w.])\d[\d,]*(?:\.\d+)?")
LIST_MARKER = re.compile(r"^\s*\d+[.)]\s", re.MULTILINE)
SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z])")
DATE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")
SCALES = {"thousand": 1e3, "k": 1e3, "million": 1e6, "m": 1e6, "billion": 1e9}


def _known(successes: list["Attempt"]) -> set[float]:
    """Numbers in the results, in the SQL that ran (e.g. a year or a LIMIT) and row counts."""
    known: set[float] = set()

    def add(value: Any) -> None:
        if isinstance(value, bool) or value is None:
            return
        if isinstance(value, int | float):
            known.add(abs(float(value)))
        else:
            # Dates and text: 2023-10-28 gives 2023, 10 and 28; 10248/05 gives both parts.
            known.update(float(n) for n in re.findall(r"\d+(?:\.\d+)?", str(value)))

    for attempt in successes:
        known.add(float(len(attempt.result.rows)))
        if attempt.result.total is not None:
            known.add(float(attempt.result.total))
        add(attempt.query.written if attempt.query else attempt.sql)  # not the LIMIT code added
        for row in attempt.result.rows:
            for value in row:
                add(value)
    return known


def _phrases(text: str) -> set[tuple[str, str]]:
    """Numbers with the word after them, such as ("30", "days")."""
    return {(n, w.lower()) for n, w in re.findall(r"(\d[\d,]*)\s+([A-Za-z]+)", text)
            if w.lower() not in SCALES}


def ungrounded_numbers(answer: str, successes: list["Attempt"], question: str = "") -> list[str]:
    """Numbers in the answer that no executed query explains. Rounding is accepted, and so is
    repeating a phrase of the question ("in the last 30 days")."""
    asked = _phrases(question)
    text = LIST_MARKER.sub("", answer)
    known = _known(successes)
    # A whole date must be real too, not only its year, month and day.
    real = " ".join([question, *(a.sql for a in successes),
                     *(str(v) for a in successes for row in a.result.rows for v in row)])
    missing = [d for d in dict.fromkeys(DATE.findall(text)) if d not in real]
    for match in NUMBER.finditer(text):
        token = match.group().rstrip(",")
        value = float(token.replace(",", ""))
        decimals = len(token.split(".")[1]) if "." in token else 0
        tolerance = 0.5 * 10**-decimals + 1e-6  # 2.905 may be written as 2.91
        rest = text[match.end():].lstrip()
        word = re.match(r"[A-Za-z]+", rest)
        if word and (token, word.group().lower()) in asked:
            continue
        scale = SCALES.get(word.group().lower(), 1.0) if word else 1.0
        if rest.startswith("%"):
            found = any(abs(value - k) <= tolerance or abs(value - k * 100) <= tolerance for k in known)
        else:
            found = any(abs(value - k / scale) <= tolerance for k in known)
        if not found and token not in missing:
            missing.append(token)
    return missing


def without_ungrounded(answer: str, successes: list["Attempt"], question: str = "") -> str:
    """The answer without the sentences and list items whose numbers no query explains. Empty if no
    confirmed number is left."""
    lines = []
    for line in answer.splitlines():
        kept = [s for s in SENTENCE_END.split(line) if not ungrounded_numbers(s, successes, question)]
        if kept or not line.strip():
            lines.append(" ".join(kept))
    text = re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()
    return text if NUMBER.search(LIST_MARKER.sub("", text)) else ""
