"""What each source holds, for the router and the rewrite: an overview, not rules.

    documents     each live document this role may read: title, the description Qwen wrote at
                  ingestion (reviewed by the admin), and its section headings
    user          who is asking, from the login: a customer sees only their own records
    database      each table this role may use, with the description stored in PostgreSQL.
                  Columns are left out: with them the rewrite wrote column names.
    conversation  a fixed note on what the conversations hold

The same Qwen wrote the descriptions, so its own words are what the questions are compared with.
Nothing here is written by hand except the notes on the user and the conversation. One overview per role, read
again every few minutes, so a new document shows up without a restart.
"""

import asyncio
import logging
import time

from ingestion.storage import LocalStorage

from .clients import ServiceError, Services
from .nodes import NodeStore
from .prompts import OVERVIEW_TEXTS
from .retrieval import AUDIENCES
from . import settings

log = logging.getLogger("chat")


class Overview:
    @classmethod
    def of(cls, services: Services) -> "Overview":
        """Reading the sections from the stored documents."""
        return cls(services, NodeStore(LocalStorage(settings.STORAGE_DIR)))

    def __init__(self, services: Services, nodes: NodeStore) -> None:
        self._services, self._nodes = services, nodes
        self._texts: dict[str, tuple[float, str]] = {}  # role -> (valid until, text)
        self._lock = asyncio.Lock()

    async def text(self, role: str) -> str:
        """Raises ServiceError if there is none yet and a source can't be read. A stale one is
        used while a source is down."""
        async with self._lock:
            until, text = self._texts.get(role, (0.0, ""))
            if time.monotonic() <= until:
                return text
            try:
                text = await self._build(role)
            except ServiceError as e:
                if not text:
                    raise
                log.warning("Using the previous overview: %s", e)
                return text
            self._texts[role] = (time.monotonic() + settings.OVERVIEW_REFRESH_S, text)
            return text

    async def _build(self, role: str) -> str:
        documents, tables = await asyncio.gather(self.documents(role), self.tables(role))
        return OVERVIEW_TEXTS["overview"].format(
            user=OVERVIEW_TEXTS["customer" if role == "customer" else "staff"],
            documents=documents or OVERVIEW_TEXTS["no_documents"], tables=tables,
            conversation=OVERVIEW_TEXTS["conversation"])

    async def documents(self, role: str) -> str:
        readable = [d for d in await self._services.documents()
                    if not d["deleted"] and d["live_version"] and d["audience"] in AUDIENCES[role]]
        parts = []
        for d in sorted(readable, key=lambda d: d["title"]):
            sections = await self._sections(d["document_id"], d["live_version"])
            parts.append(OVERVIEW_TEXTS["document"].format(
                title=d["title"], description=d["description"].strip(),
                sections="\n".join(sections) or OVERVIEW_TEXTS["no_sections"]))
        return "\n\n".join(parts)

    async def _sections(self, document_id: str, version: int) -> list[str]:
        """The section headings below the title, in the document's order, indented by level."""
        try:
            nodes = await self._nodes.load(document_id, version)
        except Exception as e:  # a missing file must not stop the chat; the description is still there
            log.warning("No sections for %s v%s: %r", document_id, version, e)
            return []
        seen: dict[tuple[str, ...], None] = {}
        for node in nodes.values():
            path = node.heading_path[1:1 + settings.OVERVIEW_HEADING_DEPTH]
            for depth in range(1, len(path) + 1):
                seen.setdefault(path[:depth])
        return [f"{'  ' * (len(p) - 1)}- {p[-1]}" for p in seen]

    async def tables(self, role: str) -> str:
        return "\n".join(OVERVIEW_TEXTS["table"].format(name=t["name"], description=t["description"])
                         for t in await self._services.tables(role))
