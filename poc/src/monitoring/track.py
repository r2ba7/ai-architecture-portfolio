"""The track of a message: one log line for each stage it goes through, written as the stage ends.

    {"event": "stage", "time": ..., "level": "WARNING", "message_id": "3fa9c1d2",
     "stage": "documents", "text": "found after searching again in other words", ...}

level (the colours are Grafana's)
       DEBUG    grey    what is being done now
       INFO     blue    went well
       WARNING  yellow  worked, but not at the first try, or the message was stopped on purpose
       ERROR    red     something is broken

Several services write lines for one message. They share its message_id, which the Backend makes up
and passes on in a header. The lines go to the log of each service, and from there to Loki.

No line may hold text of the user, the answer, a source or a query: text is for fixed words and
numbers only. The last line has the conversation_id and turn under which PostgreSQL has the texts.
"""

import json
import logging
import sys
import time
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, Literal
from uuid import uuid4

Level = Literal["DEBUG", "INFO", "WARNING", "ERROR"]
HEADER = "X-Message-ID"

log = logging.getLogger("track")
log.setLevel(logging.INFO)
log.propagate = False
if not log.handlers:
    _handler = logging.StreamHandler(sys.stdout)
    _handler.setFormatter(logging.Formatter("%(message)s"))  # only the JSON, so that Loki can read it
    log.addHandler(_handler)

_message: ContextVar[str | None] = ContextVar("message", default=None)


def new_message() -> str:
    """Start the track of a message. Returns its ID: short, because people read it."""
    message_id = uuid4().hex[:8]
    _message.set(message_id)
    return message_id


def follow(headers: Mapping[str, str]) -> None:
    """Continue the track of the message this request belongs to, if any."""
    _message.set(headers.get(HEADER))


def headers() -> dict[str, str]:
    """To pass the track on to the next service."""
    message_id = _message.get()
    return {HEADER: message_id} if message_id else {}


def track(stage: str, level: Level, text: str, **details: Any) -> None:
    """Write one line. Does nothing outside a message, e.g. in tests."""
    if not (message_id := _message.get()):
        return
    log.info(json.dumps({
        "event": "stage", "time": datetime.now(UTC).isoformat(), "level": level,
        "message_id": message_id, "stage": stage, "text": text, **details}))


@dataclass
class Result:
    """What the line of a stage will say. The code of the stage fills it in."""

    level: Level = "INFO"
    text: str = "done"
    details: dict[str, Any] = field(default_factory=dict)

    def set(self, level: Level, text: str, **details: Any) -> None:
        self.level, self.text = level, text
        self.details |= details


@contextmanager
def stage(name: str, **details: Any) -> Iterator[Result]:
    """One line when the block ends, with its time. If it breaks: a red one."""
    result, start = Result(details=details), time.perf_counter()
    try:
        yield result
    except Exception as e:  # without its text, which could quote the message
        service = getattr(e, "service", None)
        result.set("ERROR", f"{service} is not available" if service else f"broke: {type(e).__name__}")
        raise
    except BaseException:  # the user left: the Backend says so
        result = None
        raise
    finally:
        if result:
            track(name, result.level, result.text,
                  seconds=round(time.perf_counter() - start, 2), **result.details)
