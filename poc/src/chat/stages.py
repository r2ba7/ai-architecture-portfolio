"""What the log says about how a part of the question was answered (monitoring/track.py)."""

from monitoring.track import Result, track

from .state import Part, PartState, position

NAMES = {"documents": "documents", "orders": "database", "memory": "conversation", "other": "fixed reply",
         "clarify": "asking back"}


def show_path(part: Part) -> None:
    """From the memory, starting from a similar earlier question, or the normal way."""
    way = {
        "memory": "answer from the latest messages",
        "other": "fixed reply, nothing to look up",
        "clarify": "asking the user what is missing",
    }.get(part.place) or (
        f"{NAMES[part.place]}, starting from a similar earlier question" if part.match
        else f"{NAMES[part.place]}, the normal way")
    if part.topics > 1:
        way += f", {part.topics} topics together"
    track("path", "INFO", way, place=part.place, similar_question=part.match is not None, **position())


def describe(line: Result, part: Part, answer: PartState) -> None:
    if answer.get("shortcut") == "used":
        track("similar question", "INFO", f"led to the answer ({answer.get('reuse') or 'same'})", **position())
    elif answer.get("shortcut") == "fell_back":
        track("similar question", "WARNING", "did not lead to an answer, so the normal way was taken",
              **position())
    {"documents": _documents, "orders": _database, "memory": _memory, "other": _other, "clarify": _other}[part.place](
        line, answer)


def _documents(line: Result, answer: PartState) -> None:
    sources, again = len(answer.get("sources", [])), answer.get("rewritten", False)
    line.details |= {"sources": sources, "searched_again": again,
                     "corrections": max(0, answer.get("corrections", 0))}
    if answer["outcome"] != "answered":
        line.set("WARNING", "no answer found" + (", also after searching again" if again else ""))
    elif again:
        line.set("WARNING", f"answered from {sources} source(s), after searching again in other words")
    else:
        line.set("INFO", f"answered from {sources} source(s)")


def _database(line: Result, answer: PartState) -> None:
    reports = answer.get("database", [])
    queries = [q for r in reports for q in r.queries]
    wrong = sum(q.error is not None for q in queries)
    unanswered = sum(r.status != "answered" for r in reports)
    line.details |= {"queries": len(queries), "wrong_queries": wrong}
    tried = f"{len(queries)} queries, {wrong} of them wrong"
    if answer["outcome"] == "failed":
        line.set("ERROR", f"no answer: {tried}")
    elif answer["outcome"] == "refused":
        line.set("WARNING", "refused: not allowed for this user, or not a question")
    elif answer["outcome"] == "not_found":
        line.set("WARNING", f"not in the database: {tried}")
    elif unanswered:
        line.set("WARNING", f"answered {len(reports) - unanswered} of {len(reports)} questions: {tried}")
    elif any(r.verdict != "approved" for r in reports):
        line.set("WARNING", f"answered, but the check could not confirm it: {tried}")
    elif wrong or any(r.answered_by == "validator" for r in reports):
        line.set("WARNING", f"answered after a correction: {tried}")
    else:
        line.set("INFO", f"answered with {len(queries)} queries")


def _memory(line: Result, answer: PartState) -> None:
    if answer["outcome"] == "answered":
        line.set("INFO", "answered from the latest messages")
    else:
        line.set("WARNING", "not in the latest messages")


def _other(line: Result, answer: PartState) -> None:
    line.set("INFO", "sent")
