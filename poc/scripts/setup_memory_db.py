"""Create the conversation tables (schema `memory`), written by the Backend.

Additive and idempotent: it never drops or changes other tables.

    memory.conversations         one row per conversation: owner, times, rating
    memory.conversation_history  one row per turn: message, answer, metadata

Row-level security: the Backend's role `ops_app` only sees conversations of the signed-in user
(app.username, app.role and app.customer_id, set from the verified login token). Without an
identity it sees nothing. The role is part of it, so an account whose role changes can't read
answers it got with its old permissions.

`ops_app` may read and add rows, and change only the last activity time and the rating. The SQL
agent's role has no access to this schema.

Run:  uv run python scripts/setup_memory_db.py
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
AGENT_ROLE = "ops_sql_agent"

SCHEMA = """
CREATE SCHEMA IF NOT EXISTS memory;
REVOKE ALL ON SCHEMA memory FROM PUBLIC;

CREATE TABLE IF NOT EXISTS memory.conversations (
    conversation_id UUID PRIMARY KEY,
    username        TEXT NOT NULL,                    -- no foreign key: setup_db.py recreates users
    role            TEXT NOT NULL CHECK (role IN ('admin', 'employee', 'customer')),
    customer_id     TEXT,
    started_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    last_active_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    rating          TEXT CHECK (rating IN ('good', 'neutral', 'bad')),
    rated_at        TIMESTAMPTZ,
    CHECK ((role = 'customer') = (customer_id IS NOT NULL)),
    CHECK ((rating IS NULL) = (rated_at IS NULL))
);

CREATE INDEX IF NOT EXISTS conversations_owner_idx
    ON memory.conversations(username, last_active_at DESC);

CREATE TABLE IF NOT EXISTS memory.conversation_history (
    conversation_id UUID NOT NULL REFERENCES memory.conversations(conversation_id) ON DELETE CASCADE,
    turn            INTEGER NOT NULL CHECK (turn > 0),
    message         TEXT NOT NULL,
    answer          TEXT NOT NULL,                    -- for a failed turn, the error the user saw
    metadata        JSONB NOT NULL DEFAULT '{}',      -- outcome, route, sources, timings, tokens, ...
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (conversation_id, turn)
);

ALTER TABLE memory.conversations ENABLE ROW LEVEL SECURITY;
ALTER TABLE memory.conversation_history ENABLE ROW LEVEL SECURITY;

DROP POLICY IF EXISTS owner_only ON memory.conversations;
CREATE POLICY owner_only ON memory.conversations USING (
    username = current_setting('app.username', true)
    AND role = current_setting('app.role', true)
    AND customer_id IS NOT DISTINCT FROM NULLIF(current_setting('app.customer_id', true), '')
);

-- The subquery is filtered by the policy above.
DROP POLICY IF EXISTS owner_only ON memory.conversation_history;
CREATE POLICY owner_only ON memory.conversation_history USING (
    EXISTS (SELECT 1 FROM memory.conversations c
            WHERE c.conversation_id = conversation_history.conversation_id)
);
"""

GRANTS = """
REVOKE ALL ON memory.conversations, memory.conversation_history FROM {app};
GRANT USAGE ON SCHEMA memory TO {app};
GRANT SELECT, INSERT ON memory.conversations, memory.conversation_history TO {app};
GRANT UPDATE (last_active_at, rating, rated_at) ON memory.conversations TO {app};
"""

NO_AGENT_ACCESS = """
REVOKE ALL ON memory.conversations, memory.conversation_history FROM {agent};
REVOKE ALL ON SCHEMA memory FROM {agent};
"""


def main() -> None:
    load_dotenv(ROOT / ".env")
    with psycopg.connect(
        host=PG_HOST, port=PG_PORT, user="postgres",
        password=os.environ["PG_SUPERUSER_PASSWORD"], dbname=DB_NAME,
    ) as conn:
        conn.execute(SCHEMA)
        conn.execute(sql.SQL(GRANTS).format(app=sql.Identifier(APP_ROLE)))
        # The agent's role is created by setup_sql_agent_role.py, possibly later.
        if conn.execute("SELECT 1 FROM pg_roles WHERE rolname = %s", (AGENT_ROLE,)).fetchone():
            conn.execute(sql.SQL(NO_AGENT_ACCESS).format(agent=sql.Identifier(AGENT_ROLE)))
        conn.commit()
    print("Conversation tables ready; owner-only access for", APP_ROLE)


if __name__ == "__main__":
    main()
