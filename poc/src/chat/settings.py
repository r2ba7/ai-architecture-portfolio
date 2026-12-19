"""Chat Service settings, read from the repo-root .env (defaults suit the local PoC)."""

import os

from ingestion import settings as ingestion_settings  # also loads .env
from models import settings as model_settings

CHAT_PORT = int(os.getenv("CHAT_PORT", "8005"))

# Services it calls
GUARD_URL = os.getenv("GUARD_URL", f"http://127.0.0.1:{model_settings.GUARD_PORT}")
GATEWAY_URL = ingestion_settings.GATEWAY_URL  # LLMs
DECISION_GATEWAY_URL = os.getenv(
    "DECISION_GATEWAY_URL", f"http://127.0.0.1:{model_settings.DECISION_GATEWAY_PORT}"
)
EMBEDDING_URL = ingestion_settings.EMBEDDING_URL
RERANKER_URL = os.getenv("RERANKER_URL", f"http://127.0.0.1:{model_settings.RERANKER_PORT}")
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

# Answer
ANSWER_MAX_TOKENS = int(os.getenv("ANSWER_MAX_TOKENS", "500"))
ANSWER_TEMPERATURE = float(os.getenv("ANSWER_TEMPERATURE", "0.1"))
