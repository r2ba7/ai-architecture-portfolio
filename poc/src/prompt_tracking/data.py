"""The data that scores depend on, as lines of text, so that every edit can be seen and compared.

    evals/questions/<area>/<name>.jsonl   one line per test question with its expected result
    documents            one line per document that can be searched now
    database             per Northwind table: its number of rows and a fingerprint of them, its
                         columns with their descriptions, and the rules on who sees which rows

The models and settings are read in setup.py. store.py gives every new content a version number. The rows of the database aren't copied, the
lines only tell which table changed. The PDF of every document version stays in the object storage.
"""

import hashlib
import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import psycopg
from psycopg import sql

from sql_agent.tables import STAFF_TABLES as NORTHWIND_TABLES

from . import settings
from .client import DATABASE, DOCUMENTS


@dataclass(frozen=True)
class Data:
    name: str
    source: str  # where it comes from
    lines: list[str]

    @property
    def fingerprint(self) -> str:
        return hashlib.sha256("\n".join(self.lines).encode()).hexdigest()[:12]


def eval_lines(path: Path) -> list[str]:
    """Spaces, line endings and the order of the fields make no difference."""
    return [json.dumps(json.loads(line), sort_keys=True, ensure_ascii=False)
            for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def eval_path(name: str) -> Path:
    """Every file has its own name, so its folder is only for people. If it doesn't exist: where it was looked for."""
    folder = settings.EVALS_DIR / "questions"
    return next(folder.rglob(f"{name}.jsonl"), folder / f"{name}.jsonl")


def eval_data(name: str, lines: list[str]) -> Data:
    path = eval_path(name)
    return Data(name, f"poc/evals/{path.relative_to(settings.EVALS_DIR).as_posix()}", lines)


def eval_files() -> list[Data]:
    return [eval_data(p.stem, eval_lines(p)) for p in sorted((settings.EVALS_DIR / "questions").rglob("*.jsonl"))]


def _connect() -> psycopg.Connection:
    return psycopg.connect(
        host=settings.DB_HOST, port=settings.DB_PORT, dbname=settings.DB_NAME, user=settings.DB_USER,
        password=settings.DB_PASSWORD, connect_timeout=5)


def documents() -> Data:
    with _connect() as conn:
        rows = conn.execute(
            "SELECT v.document_id, v.version, v.title, v.audience, v.content_hash, v.chunk_count, v.description "
            "FROM documents d JOIN document_versions v "
            "  ON v.document_id = d.document_id AND v.version = d.current_version "
            "WHERE d.deleted_at IS NULL ORDER BY v.document_id").fetchall()
    fields = ("document", "version", "title", "audience", "file_sha256", "passages", "description")
    return Data(DOCUMENTS, "PostgreSQL: documents, document_versions",
                [json.dumps(dict(zip(fields, row, strict=True)), ensure_ascii=False) for row in rows])


def database() -> Data:
    lines = []
    with _connect() as conn:
        conn.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY")  # all tables at one moment
        conn.execute("SELECT set_config('app.role', 'admin', true), set_config('app.customer_id', '', true), "
                     "set_config('TimeZone', 'UTC', true), set_config('DateStyle', 'ISO', true)")
        for table in sorted(NORTHWIND_TABLES):
            # The sum of the rows' hashes doesn't depend on their order.
            count, total = conn.execute(sql.SQL(
                "SELECT count(*), coalesce(sum(hashtextextended(t::text, 0)), 0) FROM {} t"
            ).format(sql.Identifier(table))).fetchone()
            lines.append(f"{table}: {count} rows, fingerprint {hashlib.sha256(str(total).encode()).hexdigest()[:12]}")
            about = conn.execute(
                "SELECT obj_description(%s::regclass, 'pg_class')", (table,)).fetchone()[0]
            lines.append(f"{table}: {about or 'no description'}")
            lines += [f"{table}.{column} {kind}: {text or 'no description'}" for column, kind, text in conn.execute(
                "SELECT attname, format_type(atttypid, atttypmod), col_description(attrelid, attnum) "
                "FROM pg_attribute WHERE attrelid = %s::regclass AND attnum > 0 AND NOT attisdropped "
                "ORDER BY attnum", (table,))]
            lines += [f"{table} rule {name}: {' '.join(rule.split())}" for name, rule in conn.execute(
                "SELECT policyname, qual FROM pg_policies WHERE schemaname = 'public' AND tablename = %s "
                "ORDER BY policyname", (table,))]
    return Data(DATABASE, f"PostgreSQL: {settings.DB_NAME}, Northwind tables", lines)


# Read by the service itself; the questions come from the test that asked them.
LIVE: dict[str, Callable[[], Data]] = {DOCUMENTS: documents, DATABASE: database}
