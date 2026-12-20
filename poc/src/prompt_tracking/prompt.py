"""What a prompt is. Used by every service that calls a model; needs neither MLflow nor a network."""

import hashlib
import json
import re
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from functools import cached_property
from typing import Any, Self

from langchain_core.tools import BaseTool
from langchain_core.utils.function_calling import convert_to_openai_tool
from pydantic import BaseModel

ID = re.compile(r"[a-z]+(\.[a-z_]+){2}")  # <service>.<stage>.<action>


@dataclass(frozen=True, eq=False)
class Prompt:
    """Every fixed text a model gets in one kind of call. {name} marks what code fills in.

    A change to any of it changes the fingerprint, and so makes a new version.
    """

    id: str
    purpose: str
    system: str = ""
    user: str = ""
    # Other fixed texts: what fills a {name}, and messages only sent in some cases.
    texts: Mapping[str, str] = field(default_factory=dict)
    tools: tuple[BaseTool, ...] = ()  # the model reads their names and descriptions too
    output: type[BaseModel] | None = None  # the form it has to fill in

    def __post_init__(self) -> None:
        if not ID.fullmatch(self.id):
            raise ValueError(f"{self.id!r} is not <service>.<stage>.<action>")

    def with_output(self, output: type[BaseModel]) -> Self:
        return replace(self, output=output)

    @cached_property
    def full_text(self) -> str:
        """Everything in one text, so that two versions can be compared line by line."""
        sections = [("SYSTEM", self.system), ("USER", self.user)]
        sections += [(f"TEXT {name}", text) for name, text in self.texts.items()]
        sections += [(f"TOOL {tool.name}", _json(convert_to_openai_tool(tool)["function"]))
                     for tool in self.tools]
        if self.output:
            sections.append(("OUTPUT", _json(self.output.model_json_schema())))
        # Line endings depend on the machine, not on the prompt.
        return "\n\n".join(
            f"=== {title} ===\n{text}" for title, text in sections if text).replace("\r\n", "\n")

    @cached_property
    def fingerprint(self) -> str:
        return hashlib.sha256(self.full_text.encode()).hexdigest()[:12]


def _json(value: Any) -> str:
    return json.dumps(value, indent=2, ensure_ascii=False)
