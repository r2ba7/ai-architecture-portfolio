"""Chat Service settings, read from the repo-root .env (defaults suit the local PoC)."""

import os

from ingestion import settings as ingestion_settings  # also loads .env
from models import settings as model_settings
from sql_agent import settings as sql_agent_settings

CHAT_PORT = int(os.getenv("CHAT_PORT", "8005"))

# Services it calls
GUARD_URL = os.getenv("GUARD_URL", f"http://127.0.0.1:{model_settings.GUARD_PORT}")
GATEWAY_URL = ingestion_settings.GATEWAY_URL  # LLMs
DECISION_GATEWAY_URL = os.getenv(
    "DECISION_GATEWAY_URL", f"http://127.0.0.1:{model_settings.DECISION_GATEWAY_PORT}"
)
EMBEDDING_URL = ingestion_settings.EMBEDDING_URL
RERANKER_URL = os.getenv("RERANKER_URL", f"http://127.0.0.1:{model_settings.RERANKER_PORT}")
SQL_AGENT_URL = os.getenv("SQL_AGENT_URL", f"http://127.0.0.1:{sql_agent_settings.SQL_AGENT_PORT}")
# Its own limit is 240 s per question, and a question may wait for the one before it.
SQL_AGENT_TIMEOUT_S = float(os.getenv("SQL_AGENT_TIMEOUT_S", "280"))
HTTP_TIMEOUT_S = float(os.getenv("CHAT_HTTP_TIMEOUT_S", "120"))

# The index and the chunk texts written by ingestion
QDRANT_URL = ingestion_settings.QDRANT_URL
NODES_COLLECTION = ingestion_settings.CHUNKS_COLLECTION
BM25_VECTOR = ingestion_settings.BM25_VECTOR
STORAGE_DIR = ingestion_settings.STORAGE_DIR

# Routing: below this probability the decision model is unsure, and the LLM decides instead
ROUTE_MIN_PROBABILITY = float(os.getenv("ROUTE_MIN_PROBABILITY", "0.66"))

# Retrieval
SEARCH_LIMIT = int(os.getenv("SEARCH_LIMIT", "20"))  # candidates from each of dense and BM25
RRF_K = int(os.getenv("RRF_K", "60"))  # the usual constant of reciprocal rank fusion
RERANK_LIMIT = int(os.getenv("RERANK_LIMIT", "10"))  # fused candidates sent to the reranker
MAX_SOURCES = int(os.getenv("MAX_SOURCES", "4"))  # matches given to the LLM
NEIGHBOURS = int(os.getenv("NEIGHBOURS", "1"))  # chunks added on each side of a winning chunk
# A longer section can't be returned whole, so only its parts compete.
SECTION_MAX_TOKENS = int(os.getenv("SECTION_MAX_TOKENS", "1500"))
CONTEXT_MAX_TOKENS = int(os.getenv("CONTEXT_MAX_TOKENS", "3000"))  # all sources together

# Document agent: its limits
MAX_REWRITES = int(os.getenv("MAX_REWRITES", "2"))  # tries to find better sources
MAX_CORRECTIONS = int(os.getenv("MAX_CORRECTIONS", "1"))  # new answers after a rejected one
MAX_QUESTIONS = int(os.getenv("MAX_QUESTIONS", "2"))  # rewritten questions per try
MAX_SECTIONS_READ = int(os.getenv("MAX_SECTIONS_READ", "2"))  # sections opened per try
OUTLINE_MAX_TOKENS = int(os.getenv("OUTLINE_MAX_TOKENS", "2000"))  # list of documents and sections
ANSWER_MAX_TOKENS = int(os.getenv("ANSWER_MAX_TOKENS", "900"))  # answer with its quotes; its check
