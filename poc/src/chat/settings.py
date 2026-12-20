"""Chat Service settings, read from the repo-root .env (defaults suit the local PoC)."""

import os

from ingestion import settings as ingestion_settings  # also loads .env
from models import settings as model_settings
from sql_agent import settings as sql_agent_settings

CHAT_PORT = int(os.getenv("CHAT_PORT", "8005"))

# Services it calls
GUARD_URL = os.getenv("GUARD_URL", f"http://127.0.0.1:{model_settings.GUARD_PORT}")
GATEWAY_URL = ingestion_settings.GATEWAY_URL  # LLMs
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

# Routing: below this probability the router is unsure. A similar question from the past, or the
# memory for what users say about themselves, then goes first.
ROUTE_MIN_PROBABILITY = float(os.getenv("ROUTE_MIN_PROBABILITY", "0.66"))

# Retrieval
SEARCH_LIMIT = int(os.getenv("SEARCH_LIMIT", "20"))  # candidates from each of dense and BM25
RRF_K = int(os.getenv("RRF_K", "60"))  # the usual constant of reciprocal rank fusion
RERANK_LIMIT = int(os.getenv("RERANK_LIMIT", "10"))  # fused candidates sent to the reranker
MAX_SOURCES = int(os.getenv("MAX_SOURCES", "5"))  # passages given to the LLM, at most
# Cross-encoder score a passage needs. A search always finds something, also when nothing fits.
# Measured with scripts/test_chat.py: low, because a right passage in other words scores low too.
PASSAGE_MIN_SCORE = float(os.getenv("PASSAGE_MIN_SCORE", "0.005"))
NEIGHBOURS = int(os.getenv("NEIGHBOURS", "1"))  # chunks added on each side of a winning chunk
# A longer section can't be returned whole, so only its parts compete.
SECTION_MAX_TOKENS = int(os.getenv("SECTION_MAX_TOKENS", "1500"))
CONTEXT_MAX_TOKENS = int(os.getenv("CONTEXT_MAX_TOKENS", "3000"))  # all sources together

# Questions answered before, to reuse the way to their answer (similar.py)
QUESTIONS_COLLECTION = os.getenv("QUESTIONS_COLLECTION", "answered_questions")
EMBEDDING_DIM = ingestion_settings.EMBEDDING_DIM
SIMILAR_CANDIDATES = int(os.getenv("SIMILAR_CANDIDATES", "5"))  # closest ones, for the cross-encoder
SIMILAR_MIN_COSINE = float(os.getenv("SIMILAR_MIN_COSINE", "0.6"))
SIMILAR_MIN_SCORE = float(os.getenv("SIMILAR_MIN_SCORE", "0.9"))  # of the cross-encoder

NAMES_REFRESH_S = float(os.getenv("NAMES_REFRESH_S", "3600"))  # names to hide in stored questions

# Document agent. If the first search gives no answer, the question is written in other words, once,
# and searched again. A passage below the minimum score also counts if enough versions found it.
REWRITES = int(os.getenv("REWRITES", "4"))  # versions, all written in one call
MIN_VOTES = int(os.getenv("MIN_VOTES", "3"))  # of these versions and the user's own question
VOTE_TOP = int(os.getenv("VOTE_TOP", "5"))  # a version votes for its best passages
MAX_CORRECTIONS = int(os.getenv("MAX_CORRECTIONS", "1"))  # new answers after a rejected one
ANSWER_MAX_TOKENS = int(os.getenv("ANSWER_MAX_TOKENS", "900"))  # answer with its quotes; its check

# Several answers in one reply (combine.py). Longer ones stay under their headings: writing them all
# again would take long.
COMBINE_MAX_CHARS = int(os.getenv("COMBINE_MAX_CHARS", "3000"))
COMBINE_MAX_TOKENS = int(os.getenv("COMBINE_MAX_TOKENS", "1200"))
