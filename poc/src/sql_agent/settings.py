"""SQL agent settings, read from the repo-root .env.

Everything is overridable by environment variable; defaults suit the local PoC.
"""

import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[3]  # repo root
load_dotenv(ROOT / ".env")

# Service
SQL_AGENT_PORT = int(os.getenv("SQL_AGENT_PORT", "8008"))

# PostgreSQL, as the dedicated read-only role (scripts/setup_sql_agent_role.py)
DB_HOST = os.getenv("DB_HOST", "localhost")
DB_PORT = int(os.getenv("DB_PORT", "5432"))
DB_NAME = os.getenv("DB_NAME", "ops_assistant")
DB_USER = os.getenv("SQL_AGENT_DB_USER", "ops_sql_agent")
DB_PASSWORD = os.environ["SQL_AGENT_DB_PASSWORD"]
DB_CONNINFO = (
    f"host={DB_HOST} port={DB_PORT} dbname={DB_NAME} user={DB_USER} password={DB_PASSWORD}"
)
QUERY_TIMEOUT_MS = int(os.getenv("SQL_AGENT_QUERY_TIMEOUT_MS", "10000"))

# "Today" for date questions (YYYY-MM-DD). Empty = the newest order date in the database.
SIMULATED_TODAY = os.getenv("SIMULATED_TODAY", "")

# Other services
GATEWAY_URL = os.getenv("GATEWAY_URL", f"http://127.0.0.1:{os.getenv('GATEWAY_PORT', '8003')}")

DECISION_GATEWAY_URL = os.getenv(
    "DECISION_GATEWAY_URL", f"http://127.0.0.1:{os.getenv('DECISION_GATEWAY_PORT', '8009')}")
DECISION_TIMEOUT_S = float(os.getenv("DECISION_TIMEOUT_S", "15"))
# Is a customer asking about other customers? The LLM says so. True: ask the decision model
# instead (it needs the Decision Service and the Decision Gateway), and the LLM if that is less sure
# than SCOPE_MIN_PROBABILITY.
SCOPE_BY_DECISION_MODEL = os.getenv("SCOPE_BY_DECISION_MODEL", "false").lower() == "true"
SCOPE_MIN_PROBABILITY = float(os.getenv("SCOPE_MIN_PROBABILITY", "0.66"))

# LLM
MODEL_NAME = os.getenv("SQL_AGENT_MODEL", "gateway")  # the gateway picks the real model
TEMPERATURE = float(os.getenv("SQL_AGENT_TEMPERATURE", "0.3"))
TOP_P = float(os.getenv("SQL_AGENT_TOP_P", "0.95"))
# Reasoning is off: it costs the most tokens and time on the shared GPU. Only the call that repairs a
# failed query reasons (REPAIR_THINKING), with REASONING_TOKENS more room for it.
ENABLE_THINKING = os.getenv("SQL_AGENT_THINKING", "false").lower() in {"1", "true", "yes"}
REPAIR_THINKING = os.getenv("SQL_AGENT_REPAIR_THINKING", "true").lower() in {"1", "true", "yes"}
REASONING_TOKENS = int(os.getenv("SQL_AGENT_REASONING_TOKENS", "700"))
LLM_TIMEOUT_S = float(os.getenv("SQL_AGENT_LLM_TIMEOUT_S", "120"))
MAX_OUTPUT_TOKENS = int(os.getenv("SQL_AGENT_MAX_OUTPUT_TOKENS", "500"))  # per call, without reasoning

# Planning: how many things a broad question may look up, one query each, and its candidate tables
MAX_LOOKUPS = int(os.getenv("SQL_AGENT_MAX_LOOKUPS", "5"))
# Reusing an earlier question (reuse.py): below this probability it is "different".
REUSE_MIN_SAME = float(os.getenv("REUSE_MIN_SAME", "0.8"))  # 0.8: no wrong "same" in the 69-pair tune
MAX_TABLES = int(os.getenv("SQL_AGENT_MAX_TABLES", "6"))
MAX_NAMES = int(os.getenv("SQL_AGENT_MAX_NAMES", "10"))  # names of the question the model is told about

# Budgets per question. Whichever runs out first ends it with what was found.
CONTEXT_TOKENS = int(os.getenv("SQL_AGENT_CONTEXT_TOKENS", "8192"))  # Qwen's context window
MAX_STEPS = int(os.getenv("SQL_AGENT_MAX_STEPS", "8"))  # agent LLM calls
MAX_QUERIES = int(os.getenv("SQL_AGENT_MAX_QUERIES", "5"))  # run_query calls
MAX_TOTAL_TOKENS = int(os.getenv("SQL_AGENT_MAX_TOTAL_TOKENS", "45000"))  # agent input + output
MAX_REPAIRS = int(os.getenv("SQL_AGENT_MAX_REPAIRS", "2"))  # LLM calls that repair a failed query
# Hard stops per question: time and all its LLM calls together (customer check, reuse judge, plan,
# more tables, agent, repairs, writer). The GPU is shared, so one difficult question must not keep
# it busy while others wait. A question is broad if the plan gives 2 or more lookups. When a stop is
# reached, the user gets what was found so far and what is missing.
SIMPLE_DEADLINE_S = float(os.getenv("SQL_AGENT_SIMPLE_DEADLINE_S", "20"))
SIMPLE_MAX_LLM_CALLS = int(os.getenv("SQL_AGENT_SIMPLE_MAX_LLM_CALLS", "6"))
BROAD_DEADLINE_S = float(os.getenv("SQL_AGENT_BROAD_DEADLINE_S", "40"))
BROAD_MAX_LLM_CALLS = int(os.getenv("SQL_AGENT_BROAD_MAX_LLM_CALLS", "8"))
# Questions answered at the same time. One: Qwen's context window is shared by its slots.
MAX_CONCURRENT = int(os.getenv("SQL_AGENT_MAX_CONCURRENT", "1"))

# Several queries in one reply, from the plan or from a similar question: they set the budget.
EXTRA_QUERIES = int(os.getenv("SQL_AGENT_EXTRA_QUERIES", "2"))  # to fix or add some
SEVERAL_OUTPUT_TOKENS = int(os.getenv("SQL_AGENT_SEVERAL_OUTPUT_TOKENS", "1000"))

# Result sizes. A query returns at most MAX_ROWS rows; when there are more, a COUNT query (no LLM)
# gives the real number. If the question asks for no list, that many rows means a wrong query.
MAX_ROWS = int(os.getenv("SQL_AGENT_MAX_ROWS", "100"))
MAX_LLM_ROWS = int(os.getenv("SQL_AGENT_MAX_LLM_ROWS", "20"))  # up to this many, the model sees all
# Of a longer result it only sees the first ones and the number of rows. Writing out a long list
# uses up its output tokens, and then there is no answer at all.
LONG_RESULT_ROWS = int(os.getenv("SQL_AGENT_LONG_RESULT_ROWS", "10"))
MAX_LLM_CELL = int(os.getenv("SQL_AGENT_MAX_LLM_CELL", "60"))  # characters per value
REPORT_ROWS = int(os.getenv("SQL_AGENT_REPORT_ROWS", "20"))  # rows per query in the report
MAX_CELL = int(os.getenv("SQL_AGENT_MAX_CELL", "500"))
SAMPLE_ROWS = int(os.getenv("SQL_AGENT_SAMPLE_ROWS", "3"))
