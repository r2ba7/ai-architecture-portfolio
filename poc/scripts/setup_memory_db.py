"""Create the conversation and log tables (schemas `memory` and `logs`), written by the Backend.

Idempotent. It never drops a conversation or a log. Only the use of GPU, RAM and CPU, which an earlier
version kept here, is removed: Prometheus collects it now.

    memory.conversations         one row per conversation: owner, times, rating, summary
    memory.conversation_history  one row per turn: message, answer, thumbs, totals
    memory.user_facts            one row per fact the user said about themselves (at most 20)
    logs.steps                   one row per step of a turn: search, LLM call, SQL query, ...
    logs.retrieved_passages      one row per passage a search found
    logs.judgements              one row per judged turn
    logs.background_calls        one row per LLM call outside of a turn: summaries, descriptions

Row-level security: the Backend's role `ops_app` only sees conversations of the signed-in user
(app.username, app.role and app.customer_id, set from the verified login token). Without an
identity it sees nothing. The role is part of it, so an account whose role changes can't read
answers it got with its old permissions.

`ops_app` may read and add rows in `memory`, and change only times, ratings, summaries and
facts; it may delete only facts (a user keeps at most 20). In
`logs` it may only add rows, so nothing logged can reach a user through the Backend. The SQL
agent's role has no access to either schema.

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
    rating          TEXT CHECK (rating IN ('good', 'bad')),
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
    metadata        JSONB NOT NULL DEFAULT '{}',      -- outcome, route, times, tokens, cost, versions
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (conversation_id, turn)
);

-- Columns added after the first version.
ALTER TABLE memory.conversations
    ADD COLUMN IF NOT EXISTS ended_at TIMESTAMPTZ,     -- the user started a new one or logged out
    ADD COLUMN IF NOT EXISTS remembered_at TIMESTAMPTZ, -- when it went into the user's summary
    ADD COLUMN IF NOT EXISTS summary TEXT,             -- of the turns up to summary_until
    ADD COLUMN IF NOT EXISTS summary_until INTEGER;
ALTER TABLE memory.conversation_history
    ADD COLUMN IF NOT EXISTS feedback TEXT CHECK (feedback IN ('up', 'down')),
    ADD COLUMN IF NOT EXISTS feedback_at TIMESTAMPTZ;

DROP TABLE IF EXISTS memory.user_summaries;

CREATE TABLE IF NOT EXISTS memory.user_facts (
    fact_id     BIGSERIAL PRIMARY KEY,
    username    TEXT NOT NULL,
    role        TEXT NOT NULL CHECK (role IN ('admin', 'employee', 'customer')),
    customer_id TEXT,
    subject     TEXT NOT NULL,                        -- a few words: "name", "job", "date format"
    fact        TEXT NOT NULL,
    updated_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    CHECK ((role = 'customer') = (customer_id IS NOT NULL))
);

CREATE INDEX IF NOT EXISTS user_facts_owner_idx ON memory.user_facts(username, role, updated_at);

CREATE SCHEMA IF NOT EXISTS logs;
REVOKE ALL ON SCHEMA logs FROM PUBLIC;

CREATE TABLE IF NOT EXISTS logs.steps (
    conversation_id     UUID NOT NULL,
    turn                INTEGER NOT NULL,
    step                INTEGER NOT NULL CHECK (step > 0),  -- in the order they started
    kind                TEXT NOT NULL CHECK (kind IN
                            ('guard', 'route', 'search', 'llm', 'check', 'sql_part', 'sql_query',
                             'combine')),
    name                TEXT NOT NULL,                      -- e.g. write_answer
    started_ms          INTEGER NOT NULL,                   -- after the question arrived
    duration_ms         INTEGER NOT NULL,
    input               JSONB NOT NULL,
    output              JSONB NOT NULL,
    error               TEXT,
    -- LLM calls only
    provider            TEXT,
    model               TEXT,
    input_tokens        INTEGER,
    cached_input_tokens INTEGER,                            -- read from the KV cache
    output_tokens       INTEGER,                            -- reasoning included
    reasoning_tokens    INTEGER,
    ttft_ms             INTEGER,
    cost_usd            NUMERIC(12, 8),                     -- as if hosted
    PRIMARY KEY (conversation_id, turn, step),
    FOREIGN KEY (conversation_id, turn)
        REFERENCES memory.conversation_history(conversation_id, turn) ON DELETE CASCADE
);

-- Kinds added after the first version.
ALTER TABLE logs.steps DROP CONSTRAINT IF EXISTS steps_kind_check;
ALTER TABLE logs.steps ADD CONSTRAINT steps_kind_check CHECK (kind IN
    ('guard', 'route', 'search', 'llm', 'check', 'sql_part', 'sql_query', 'combine'));

-- Which prompt it was. The text of every version is in MLflow (src/prompt_tracking).
ALTER TABLE logs.steps
    ADD COLUMN IF NOT EXISTS prompt_id TEXT,            -- <service>.<stage>.<action>
    ADD COLUMN IF NOT EXISTS prompt_version INTEGER,    -- NULL if MLflow was not running
    ADD COLUMN IF NOT EXISTS prompt_fingerprint TEXT,   -- of its text
    ADD COLUMN IF NOT EXISTS memory_tokens INTEGER;     -- part of input_tokens
CREATE INDEX IF NOT EXISTS steps_prompt_idx ON logs.steps(prompt_id, prompt_version);

CREATE TABLE IF NOT EXISTS logs.background_calls (
    call_id             BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    called_at           TIMESTAMPTZ NOT NULL DEFAULT now(),
    reason              TEXT NOT NULL,                      -- summarize, describe_document
    duration_ms         INTEGER NOT NULL,
    error               TEXT,
    prompt_id           TEXT NOT NULL,
    prompt_version      INTEGER,
    prompt_fingerprint  TEXT NOT NULL,
    provider            TEXT NOT NULL,
    model               TEXT NOT NULL,
    input_tokens        INTEGER NOT NULL,
    memory_tokens       INTEGER,
    cached_input_tokens INTEGER,
    output_tokens       INTEGER NOT NULL,
    reasoning_tokens    INTEGER,
    ttft_ms             INTEGER,
    cost_usd            NUMERIC(12, 8)
);

-- What the LLM gave back, to look into a wrong summary.
ALTER TABLE logs.background_calls ADD COLUMN IF NOT EXISTS output JSONB;

CREATE TABLE IF NOT EXISTS logs.retrieved_passages (
    conversation_id UUID NOT NULL,
    turn            INTEGER NOT NULL,
    step            INTEGER NOT NULL,
    node_id         TEXT NOT NULL,      -- the text is in the version's chunks.json
    document_id     TEXT NOT NULL,
    version         INTEGER NOT NULL,
    dense_rank      INTEGER,
    bm25_rank       INTEGER,
    fused_rank      INTEGER,
    rerank_score    REAL,
    kept            BOOLEAN NOT NULL,   -- became a source for the LLM
    cited           BOOLEAN NOT NULL,   -- cited in the answer
    PRIMARY KEY (conversation_id, turn, step, node_id),
    FOREIGN KEY (conversation_id, turn, step)
        REFERENCES logs.steps(conversation_id, turn, step) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS logs.judgements (
    conversation_id UUID NOT NULL,
    turn            INTEGER NOT NULL,
    rationale       TEXT NOT NULL,
    faithful        BOOLEAN NOT NULL,
    relevant        BOOLEAN NOT NULL,
    complete        BOOLEAN NOT NULL,
    passed          BOOLEAN NOT NULL GENERATED ALWAYS AS (faithful AND relevant AND complete) STORED,
    cause           TEXT,               -- of a failure or a thumbs down
    model           TEXT NOT NULL,
    prompt_version  TEXT NOT NULL,
    judged_at       TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (conversation_id, turn, model, prompt_version),
    FOREIGN KEY (conversation_id, turn)
        REFERENCES memory.conversation_history(conversation_id, turn) ON DELETE CASCADE
);

ALTER TABLE memory.conversations DROP CONSTRAINT IF EXISTS conversations_rating_check;
ALTER TABLE memory.conversations ADD CONSTRAINT conversations_rating_check CHECK (rating IN ('good', 'bad'));
DROP TABLE IF EXISTS logs.system_metrics;
UPDATE memory.conversation_history SET metadata = metadata - 'peak' WHERE metadata ? 'peak';

ALTER TABLE memory.user_facts ENABLE ROW LEVEL SECURITY;
DROP POLICY IF EXISTS owner_only ON memory.user_facts;
CREATE POLICY owner_only ON memory.user_facts USING (
    username = current_setting('app.username', true)
    AND role = current_setting('app.role', true)
    AND customer_id IS NOT DISTINCT FROM NULLIF(current_setting('app.customer_id', true), '')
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
REVOKE ALL ON ALL TABLES IN SCHEMA memory, logs FROM {app};
GRANT USAGE ON SCHEMA memory, logs TO {app};
GRANT SELECT, INSERT ON ALL TABLES IN SCHEMA memory TO {app};
GRANT UPDATE (last_active_at, ended_at, remembered_at, rating, rated_at, summary, summary_until)
    ON memory.conversations TO {app};
GRANT UPDATE (feedback, feedback_at) ON memory.conversation_history TO {app};
GRANT UPDATE (subject, fact, updated_at), DELETE ON memory.user_facts TO {app};
GRANT USAGE ON ALL SEQUENCES IN SCHEMA memory TO {app};
GRANT INSERT ON logs.steps, logs.retrieved_passages, logs.background_calls TO {app};
"""

NO_AGENT_ACCESS = """
REVOKE ALL ON ALL TABLES IN SCHEMA memory, logs FROM {agent};
REVOKE ALL ON SCHEMA memory, logs FROM {agent};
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
    print("Conversation and log tables ready for", APP_ROLE)


if __name__ == "__main__":
    main()
