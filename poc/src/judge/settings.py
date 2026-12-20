"""Settings of the judge, read from the repo-root .env."""

import os

from ingestion.settings import STORAGE_DIR  # noqa: F401  the passages are read from there
from models import settings as model_settings

# Qwen directly, not through the LLM Gateway: that falls back to OpenRouter, and saved conversations
# must not leave this computer. A batch job can wait until Qwen is back.
QWEN_URL = model_settings.QWEN_URL
MODEL = model_settings.QWEN_MODEL_NAME

DB_CONNINFO = (
    f"host={os.getenv('DB_HOST', 'localhost')} port={os.getenv('DB_PORT', '5432')} "
    f"dbname={os.getenv('DB_NAME', 'ops_assistant')} user=ops_judge")
DB_PASSWORD = os.getenv("JUDGE_DB_PASSWORD", "")  # scripts/setup_monitoring_db.py

# A conversation is judged when it has ended, or when nobody has written in it for this long: a user
# whose session expired never ends it.
ABANDONED_AFTER_H = int(os.getenv("JUDGE_ABANDONED_AFTER_H", "24"))

MAX_OUTPUT_TOKENS = int(os.getenv("JUDGE_MAX_OUTPUT_TOKENS", "1500"))
TIMEOUT_S = float(os.getenv("JUDGE_TIMEOUT_S", "180"))
# In characters, about 3 per token for text with many numbers. All of it must fit in 8,192 tokens.
MAX_EVIDENCE_CHARS = int(os.getenv("JUDGE_MAX_EVIDENCE_CHARS", "12000"))
MAX_ANSWER_CHARS = int(os.getenv("JUDGE_MAX_ANSWER_CHARS", "4000"))
MAX_EARLIER_CHARS = int(os.getenv("JUDGE_MAX_EARLIER_CHARS", "700"))  # of each earlier message and answer
EARLIER_TURNS = int(os.getenv("JUDGE_EARLIER_TURNS", "2"))
