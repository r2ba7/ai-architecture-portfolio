"""Create what Grafana and the judge need in PostgreSQL. Idempotent; run it after setup_memory_db.py.

    ops_grafana  may only read the views in the schema `reporting`. They hold numbers, names and
                 times, but no message, answer, query, summary or username.
    ops_judge    may read conversations and their logs, also everyone's, and add judgements.
                 Nothing else. Only the batch job (src/judge) uses it.

Generates GRAFANA_DB_PASSWORD, JUDGE_DB_PASSWORD and GRAFANA_ADMIN_PASSWORD (to sign in to Grafana
as "admin") into .env if they are missing.

Run:  uv run python scripts/setup_monitoring_db.py
"""

import os
import secrets
from pathlib import Path

import psycopg
from dotenv import load_dotenv
from psycopg import sql

ROOT = Path(__file__).resolve().parents[2]
ENV_FILE = ROOT / ".env"
DB_NAME = "ops_assistant"
GRAFANA_ROLE, JUDGE_ROLE = "ops_grafana", "ops_judge"

# The views belong to the superuser, so they see every conversation; their columns are the limit.
VIEWS = """
DROP SCHEMA IF EXISTS reporting CASCADE;
CREATE SCHEMA reporting;
REVOKE ALL ON SCHEMA reporting FROM PUBLIC;

CREATE VIEW reporting.answers AS
SELECT h.created_at, c.role, h.metadata->>'outcome' AS outcome,
    (SELECT string_agg(DISTINCT p->>'place', ' + ' ORDER BY p->>'place')
     FROM jsonb_array_elements(h.metadata->'parts') p) AS places,
    (h.metadata->>'duration_ms')::numeric / 1000 AS seconds,
    (h.metadata->'totals'->>'ttft_ms_average')::numeric / 1000 AS first_token_seconds,
    (h.metadata->'totals'->>'llm_calls')::int AS llm_calls,
    (h.metadata->'totals'->>'input_tokens')::int AS input_tokens,
    (h.metadata->'totals'->>'cached_input_tokens')::int AS cached_input_tokens,
    (h.metadata->'totals'->>'memory_tokens')::int AS memory_tokens,
    (h.metadata->'totals'->>'output_tokens')::int AS output_tokens,
    (h.metadata->'totals'->>'reasoning_tokens')::int AS reasoning_tokens,
    (h.metadata->'totals'->>'cost_usd')::numeric AS cost_usd,
    h.feedback, h.feedback_at
FROM memory.conversation_history h JOIN memory.conversations c USING (conversation_id);

CREATE VIEW reporting.conversations AS
SELECT c.started_at, c.ended_at, c.role, c.rating, c.rated_at,
    (SELECT count(*) FROM memory.conversation_history h WHERE h.conversation_id = c.conversation_id) AS messages
FROM memory.conversations c;

CREATE VIEW reporting.steps AS
SELECT h.created_at, c.role, s.kind, s.name, s.duration_ms, s.error IS NOT NULL AS failed,
    s.prompt_id, s.prompt_version, s.provider, s.model, s.input_tokens, s.cached_input_tokens,
    s.memory_tokens, s.output_tokens, s.reasoning_tokens, s.ttft_ms, s.cost_usd
FROM logs.steps s
JOIN memory.conversation_history h USING (conversation_id, turn)
JOIN memory.conversations c USING (conversation_id);

CREATE VIEW reporting.background_calls AS
SELECT called_at, reason, duration_ms, error IS NOT NULL AS failed, prompt_id, prompt_version, provider,
    model, input_tokens, cached_input_tokens, output_tokens, reasoning_tokens, ttft_ms, cost_usd
FROM logs.background_calls;

CREATE VIEW reporting.judgements AS
SELECT h.created_at, j.judged_at, c.role, h.metadata->>'outcome' AS outcome, h.feedback,
    j.passed, j.faithful, j.relevant, j.complete, j.cause, j.model, j.prompt_version
FROM logs.judgements j
JOIN memory.conversation_history h USING (conversation_id, turn)
JOIN memory.conversations c USING (conversation_id);
"""

JUDGE_POLICIES = """
DROP POLICY IF EXISTS judge_reads ON memory.conversations;
CREATE POLICY judge_reads ON memory.conversations FOR SELECT TO {judge} USING (true);
DROP POLICY IF EXISTS judge_reads ON memory.conversation_history;
CREATE POLICY judge_reads ON memory.conversation_history FOR SELECT TO {judge} USING (true);
GRANT USAGE ON SCHEMA memory, logs TO {judge};
GRANT SELECT ON memory.conversations, memory.conversation_history, logs.steps, logs.judgements TO {judge};
GRANT INSERT ON logs.judgements TO {judge};
"""


def password(name: str) -> str:
    """From .env. A missing one is generated and added there; it is never printed."""
    if value := os.getenv(name):
        return value
    value = secrets.token_urlsafe(24)
    text = ENV_FILE.read_text(encoding="utf-8")
    if text and not text.endswith("\n"):
        text += "\n"
    ENV_FILE.write_text(f"{text}{name}={value}\n", encoding="utf-8")
    print(f"Generated {name} in .env")
    return value


def create_role(conn: psycopg.Connection, name: str, secret: str, *, read_only: bool) -> None:
    role = sql.Identifier(name)
    exists = conn.execute("SELECT 1 FROM pg_roles WHERE rolname = %s", (name,)).fetchone()
    conn.execute(sql.SQL(
        "{} ROLE {} LOGIN NOSUPERUSER NOBYPASSRLS NOCREATEDB NOCREATEROLE NOREPLICATION NOINHERIT "
        "CONNECTION LIMIT 10 PASSWORD {}"
    ).format(sql.SQL("ALTER" if exists else "CREATE"), role, sql.Literal(secret)))
    conn.execute(sql.SQL("ALTER ROLE {} SET default_transaction_read_only = {}").format(
        role, sql.Literal("on" if read_only else "off")))
    conn.execute(sql.SQL("ALTER ROLE {} SET statement_timeout = '30s'").format(role))
    for schema in ("public", "memory", "logs"):  # start from nothing
        conn.execute(sql.SQL("REVOKE ALL ON ALL TABLES IN SCHEMA {} FROM {}").format(
            sql.Identifier(schema), role))
        conn.execute(sql.SQL("REVOKE ALL ON SCHEMA {} FROM {}").format(sql.Identifier(schema), role))
    conn.execute(sql.SQL("GRANT CONNECT ON DATABASE {} TO {}").format(sql.Identifier(DB_NAME), role))


def can_read(role: str, secret: str, table: str) -> bool:
    with psycopg.connect(host="localhost", user=role, password=secret, dbname=DB_NAME) as conn:
        try:
            conn.execute(sql.SQL("SELECT 1 FROM {} LIMIT 1").format(sql.Identifier(*table.split("."))))
            return True
        except psycopg.errors.InsufficientPrivilege:
            return False


def check(role: str, secret: str, allowed: tuple[str, ...], forbidden: tuple[str, ...]) -> None:
    wrong = [t for t in allowed if not can_read(role, secret, t)]
    wrong += [t for t in forbidden if can_read(role, secret, t)]
    if wrong:
        raise SystemExit(f"{role} has the wrong rights on {', '.join(wrong)}")
    print(f"{role}: reads {', '.join(allowed)}, and not {', '.join(forbidden)}")


def main() -> None:
    load_dotenv(ENV_FILE)
    grafana, judge = password("GRAFANA_DB_PASSWORD"), password("JUDGE_DB_PASSWORD")
    password("GRAFANA_ADMIN_PASSWORD")
    with psycopg.connect(
        host="localhost", user="postgres", password=os.environ["PG_SUPERUSER_PASSWORD"], dbname=DB_NAME,
    ) as conn:
        create_role(conn, GRAFANA_ROLE, grafana, read_only=True)
        create_role(conn, JUDGE_ROLE, judge, read_only=False)
        conn.execute(VIEWS)
        conn.execute(sql.SQL(
            "GRANT USAGE ON SCHEMA reporting TO {0}; GRANT SELECT ON ALL TABLES IN SCHEMA reporting TO {0}"
        ).format(sql.Identifier(GRAFANA_ROLE)))
        conn.execute(sql.SQL(JUDGE_POLICIES).format(judge=sql.Identifier(JUDGE_ROLE)))
        conn.commit()
    check(GRAFANA_ROLE, grafana,
          ("reporting.answers", "reporting.conversations", "reporting.steps",
           "reporting.background_calls", "reporting.judgements"),
          ("memory.conversation_history", "memory.conversations", "memory.user_summaries", "logs.steps",
           "logs.judgements", "public.users", "public.customers"))
    check(JUDGE_ROLE, judge,
          ("memory.conversations", "memory.conversation_history", "logs.steps", "logs.judgements"),
          ("memory.user_summaries", "public.users", "public.customers", "reporting.answers"))


if __name__ == "__main__":
    main()
