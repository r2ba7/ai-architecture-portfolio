"""Settings, read from the repo-root .env."""

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

from models import settings as model_settings
from models.qwen.layout import cache_layout

ROOT = Path(__file__).resolve().parents[3]
load_dotenv(ROOT / ".env")


# Latency budget: the time the slowest 5% of messages may take per hop (seconds, the hop's steps of
# one message added up). Grafana alerts when a hop's P95 goes over its budget. PROPOSED from the
# 100-message run on Qwen (2026-12-22, measured P95 in the comments); rewrite, router and combine
# were not in that run.
HOP_BUDGETS_S = {
    "prompt_injection": 0.2,   # guard, 0.05
    "input_agent": 4.0,        # 3.3
    "router": 1.0,             # not measured
    "similar_question": 0.3,   # 0.16
    "document_search": 0.5,    # embedding + BM25 + reranker, 0.22
    "compare": 0.5,            # 0.3
    "rewrite": 2.0,            # not measured
    "write_answer": 12.0,      # 10.0
    "verify_answer": 12.0,     # 10.9
    "sql_agent": 40.0,         # one part, 38.2
    "combine": 5.0,            # not measured
}
ANSWER_BUDGET_S = 45.0  # the whole answer, 39.2


@dataclass(frozen=True)
class Price:
    """US dollars per million tokens."""

    input: float
    cached_input: float
    output: float


# By the gateway's provider names. OpenRouter prices of 2026-12-19; it doesn't offer Qwen3.5-4B, so
# our own model is estimated with the closest one, qwen3.5-9b. Gemini is gemini-3.1-flash-lite.
LLM_PRICES = {
    "qwen": Price(input=0.085, cached_input=0.0765, output=0.125),
    "openrouter": Price(input=0.25, cached_input=0.025, output=1.50),
}


@dataclass(frozen=True)
class Settings:
    db_host: str = os.getenv("DB_HOST", "localhost")
    db_port: int = int(os.getenv("DB_PORT", "5432"))
    db_name: str = os.getenv("DB_NAME", "ops_assistant")
    db_user: str = os.getenv("DB_USER", "ops_app")
    db_password: str = os.environ["APP_DB_PASSWORD"]

    jwt_secret: str = os.environ["JWT_SECRET"]
    jwt_algorithm: str = "HS256"
    jwt_expire_minutes: int = int(os.getenv("JWT_EXPIRE_MINUTES", "60"))
    cookie_name: str = "access_token"
    cookie_secure: bool = os.getenv("COOKIE_SECURE", "false").lower() == "true"

    # Ingestion Service (admin-only document management is forwarded there)
    ingestion_url: str = os.getenv("INGESTION_URL", "http://127.0.0.1:8004")
    ingestion_timeout_s: float = float(os.getenv("INGESTION_PROXY_TIMEOUT_S", "300"))
    max_upload_mb: int = int(os.getenv("MAX_UPLOAD_MB", "25"))

    # Chat Service
    chat_url: str = os.getenv("CHAT_URL", "http://127.0.0.1:8005")
    chat_timeout_s: float = float(os.getenv("CHAT_PROXY_TIMEOUT_S", "300"))

    summary_timeout_s: float = float(os.getenv("SUMMARY_TIMEOUT_S", "60"))

    # Measurements
    llm_prices = LLM_PRICES
    hop_budgets_s = HOP_BUDGETS_S
    answer_budget_s: float = ANSWER_BUDGET_S
    context_window: int = int(os.getenv("QWEN_CTX_SIZE", "8192"))

    @property
    def kv_bytes_per_token(self) -> int | None:
        """Of Qwen's KV cache, from its GGUF file. None: the file isn't on this computer."""
        try:
            return cache_layout(model_settings.QWEN_GGUF_PATH).kv_bytes_per_token
        except (OSError, ValueError):
            return None
    langfuse_public_key: str = os.getenv("LANGFUSE_PUBLIC_KEY", "")
    langfuse_secret_key: str = os.getenv("LANGFUSE_SECRET_KEY", "")
    langfuse_base_url: str = os.getenv("LANGFUSE_BASE_URL", "").rstrip("/")

    @property
    def langfuse_enabled(self) -> bool:
        return bool(self.langfuse_public_key and self.langfuse_secret_key and self.langfuse_base_url)

    @property
    def db_conninfo(self) -> str:
        return (
            f"host={self.db_host} port={self.db_port} dbname={self.db_name} "
            f"user={self.db_user} password={self.db_password}"
        )


settings = Settings()
