"""Checks of an answer by code: are its citations, quotes and numbers real?"""

import ast
import operator
import re
from fractions import Fraction

CITATION_RE = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")  # [1] or [1, 2]
NUMBER_RE = re.compile(r"\d[\d,]*(?:\.\d+)?")
LIST_NUMBER_RE = re.compile(r"^\s*\d+[.)]\s", re.MULTILINE)  # "1. " at the start of a line
WORDS = (
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen "
    "fifteen sixteen seventeen eighteen nineteen twenty"
).split()
WORD_RE = re.compile(rf"\b(?:{'|'.join(WORDS)})\b", re.IGNORECASE)
# Days, weeks, months, hours, minutes, percent: an answer may say which one it converted with.
UNIT_CONSTANTS = {Fraction(n) for n in (5, 7, 12, 24, 52, 60, 100, 365)}
OPERATORS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
}


def cited_numbers(text: str) -> set[int]:
    return {int(n) for group in CITATION_RE.findall(text) for n in group.split(",")}


def keep_citations(text: str, allowed: set[int]) -> str:
    """Drop the citations of every other source."""

    def keep(match: re.Match[str]) -> str:
        return "".join(f"[{n}]" for n in map(int, match.group(1).split(",")) if n in allowed)

    return re.sub(r" +([.,;])", r"\1", CITATION_RE.sub(keep, text)).strip()


def renumber_citations(text: str, new: dict[int, int]) -> str:
    """Give every cited source its new number."""

    def renumber(match: re.Match[str]) -> str:
        return "".join(f"[{new[n]}]" for n in map(int, match.group(1).split(",")) if n in new)

    return CITATION_RE.sub(renumber, text)


SENTENCE_RE = re.compile(r"(?:(?<=[.!?])|(?<=[.!?]\])|(?<=\]))\s+(?=[A-Z\-])|\n+")


def without_statements(answer: str, wrong: list[str]) -> str:
    """The answer without the sentences that make these statements. Empty if one isn't found."""

    def words(text: str) -> set[str]:
        return set(re.findall(r"\w+", CITATION_RE.sub("", text).lower()))

    sentences = [s for s in SENTENCE_RE.split(answer) if s.strip()]
    remove: set[int] = set()
    for statement in wrong:
        wanted = words(statement)
        same = {i for i, s in enumerate(sentences) if wanted and (
            len(wanted & words(s)) >= 0.8 * len(wanted) or (words(s) and words(s) <= wanted))}
        if not same:
            return ""
        remove |= same
    separator = "\n" if "\n" in answer else " "
    return separator.join(s.strip() for i, s in enumerate(sentences) if i not in remove)


def numbers(text: str) -> set[Fraction]:
    found = {Fraction(n.replace(",", "")) for n in NUMBER_RE.findall(text)}
    return found | {Fraction(WORDS.index(w.lower())) for w in WORD_RE.findall(text)}


def unknown_numbers(answer: str, *known: str, calculated: set[Fraction] = frozenset()) -> list[str]:
    """Numbers (written in digits) of the answer that are in none of the known texts."""
    allowed = set(calculated).union(*(numbers(text) for text in known))
    text = LIST_NUMBER_RE.sub("", CITATION_RE.sub("", answer))
    return [n for n in NUMBER_RE.findall(text) if Fraction(n.replace(",", "")) not in allowed]


def is_quote(quote: str, source: str) -> bool:
    """Is this sentence really in the source? Small copying slips are fine, other numbers aren't."""
    words = re.findall(r"\w+", quote.lower())
    if len(words) < 2:
        return False
    known = set(re.findall(r"\w+", source.lower()))
    return sum(w in known for w in words) / len(words) >= 0.9 and not unknown_numbers(quote, source)


def evaluate(expression: str) -> Fraction:
    """Value of plain arithmetic such as "16 * 7" or "15 minutes / 60". Else ValueError."""

    def value(node: ast.expr) -> Fraction:
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return Fraction(str(node.value))
        if isinstance(node, ast.BinOp) and type(node.op) in OPERATORS:
            return OPERATORS[type(node.op)](value(node.left), value(node.right))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            return -value(node.operand)
        raise ValueError(f"not plain arithmetic: {expression[:60]}")

    plain = expression.replace("×", "*").replace("÷", "/")
    plain = re.sub(r"(?<=\d),(?=\d{3})|[A-Za-z$%]+", "", plain)  # 1,000 and units
    try:
        return value(ast.parse(plain.strip(), mode="eval").body)
    except (SyntaxError, ZeroDivisionError, RecursionError) as e:
        raise ValueError(f"not plain arithmetic: {expression[:60]}") from e


def results_of(calculations: list[str]) -> set[Fraction]:
    """What the calculations give when code does them, also rounded to 0, 1 and 2 decimals,
    and the unit constants they use."""
    values: set[Fraction] = set()
    for calculation in calculations:
        try:
            result = evaluate(calculation.split("=")[0])
        except ValueError:
            continue  # its numbers stay unknown, so an answer using them is rejected
        values |= numbers(calculation.split("=")[0]) & UNIT_CONSTANTS
        values |= {result, *(Fraction(round(result, digits)) for digits in (0, 1, 2))}
    return values
