"""Create the document registry tables used by the Ingestion Service.

Additive and idempotent: it never drops or changes the Northwind or users tables.

    documents          one row per logical document (stable document_id)
    document_versions  one row per uploaded version (hash, status, description, ...)

The app role `ops_app` may read, insert and update them (no DELETE: deletes are soft).

Run:  uv run python scripts/setup_documents_db.py
"""

import os
from pathlib import Path

import psycopg
from dotenv import load_dotenv
from psycopg import sql

ROOT = Path(__file__).resolve().parents[2]
PG_HOST = "localhost"
PG_PORT = 5432
DB_NAME = "ops_assistant"
APP_ROLE = "ops_app"

SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    document_id     TEXT PRIMARY KEY,                 -- stable id, from the file name
    file_name       TEXT NOT NULL,
    current_version INTEGER,                          -- the live (searchable) version, if any
    deleted_at      TIMESTAMPTZ,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS document_versions (
    document_id   TEXT NOT NULL REFERENCES documents(document_id),
    version       INTEGER NOT NULL CHECK (version > 0),
    content_hash  TEXT NOT NULL,                      -- sha256 of the uploaded file
    title         TEXT NOT NULL,
    description   TEXT NOT NULL,
    audience      TEXT NOT NULL CHECK (audience IN ('staff', 'all')),
    status        TEXT NOT NULL CHECK (status IN
                      ('pending', 'processing', 'done', 'failed', 'superseded', 'deleted')),
    error         TEXT,
    page_count    INTEGER NOT NULL,
    chunk_count   INTEGER,
    version_info  TEXT,                               -- e.g. "Last updated: March 2, 2020"
    storage_key   TEXT NOT NULL,                      -- object storage prefix of this version
    uploaded_by   TEXT NOT NULL,
    created_at    TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at    TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (document_id, version)
);

CREATE INDEX IF NOT EXISTS document_versions_status_idx ON document_versions(status);

-- Job progress shown in the admin UI (added after the first version of this script).
ALTER TABLE document_versions ADD COLUMN IF NOT EXISTS stage TEXT;
ALTER TABLE document_versions ADD COLUMN IF NOT EXISTS progress INTEGER NOT NULL DEFAULT 0
    CHECK (progress BETWEEN 0 AND 100);
"""


def main() -> None:
    load_dotenv(ROOT / ".env")
    with psycopg.connect(
        host=PG_HOST, port=PG_PORT, user="postgres",
        password=os.environ["PG_SUPERUSER_PASSWORD"], dbname=DB_NAME,
    ) as conn:
        conn.execute(SCHEMA)
        app = sql.Identifier(APP_ROLE)
        for table in ("documents", "document_versions"):
            conn.execute(
                sql.SQL("GRANT SELECT, INSERT, UPDATE ON {} TO {}").format(sql.Identifier(table), app)
            )
        conn.commit()
    print("Document tables ready; granted SELECT, INSERT, UPDATE to", APP_ROLE)


if __name__ == "__main__":
    main()
