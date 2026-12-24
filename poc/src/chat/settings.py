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
# The conversation step reads the latest messages there (ops_assistant/routes/internal.py).
BACKEND_URL = os.getenv("BACKEND_URL", "http://127.0.0.1:8000")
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
# Measured with evals/scripts/test_chat.py: low, because a right passage in other words scores low too.
PASSAGE_MIN_SCORE = float(os.getenv("PASSAGE_MIN_SCORE", "0.005"))
# Off: no score is needed, the best MAX_SOURCES by rank go to the writer, which says itself if they
# don't answer. Measured on the document test set: the reranker puts the right chunk first for 90% of
# answerable questions and in the top 5 for 96%, but 0.005 kept it for only 85%. PASSAGE_MIN_SCORE
# still decides which neighbours come along.
SCORE_THRESHOLD = os.getenv("SCORE_THRESHOLD", "false").lower() == "true"
NEIGHBOURS = int(os.getenv("NEIGHBOURS", "1"))  # chunks added on each side of a winning chunk
# ...only those the cross-encoder scores against the winning chunk at PASSAGE_MIN_SCORE or more.
# (Tried before against the question, at 0.9 of the chunk's score, with no rewrite and no votes: it
# answered less, 73 of the first 99 document questions against 82.)
NEIGHBOUR_SCORES = os.getenv("NEIGHBOUR_SCORES", "true").lower() == "true"
# Off: the writer's "not found" is the answer, to keep the load down. On: the question is searched
# once more in REWRITES versions first (measured on: 134/152 against about 131, but 24 questions
# took about 6 s longer, for 3 more answers).
REWRITE = os.getenv("REWRITE", "false").lower() == "true"
REWRITES = int(os.getenv("REWRITES", "4"))  # versions, all written in one call
REWRITE_SOURCES = int(os.getenv("REWRITE_SOURCES", "5"))  # passages taken after fusing the versions
# A longer section can't be returned whole, so only its parts compete.
SECTION_MAX_TOKENS = int(os.getenv("SECTION_MAX_TOKENS", "1500"))
CONTEXT_MAX_TOKENS = int(os.getenv("CONTEXT_MAX_TOKENS", "3000"))  # all sources together

# The memory (past.py): highlight lines of the user's conversations, one vector each. The input agent
# fetches them by topic and/or time, up to this many tokens. Similarity counts half after HALF_LIFE days.
SUMMARIES_COLLECTION = os.getenv("SUMMARIES_COLLECTION", "conversation_summaries")  # one point per conversation
MEMORY_HALF_LIFE_DAYS = float(os.getenv("MEMORY_HALF_LIFE_DAYS", "180"))  # recency only breaks near-ties
MEMORY_CANDIDATES = int(os.getenv("MEMORY_CANDIDATES", "20"))  # closest summaries, ranked with the decay

# Questions answered before, to reuse the way to their answer (similar.py)
QUESTIONS_COLLECTION = os.getenv("QUESTIONS_COLLECTION", "answered_questions")
# The questions the tests use, for question drift (drift.py, evals/scripts/index_test_questions.py).
TEST_QUESTIONS_COLLECTION = os.getenv("TEST_QUESTIONS_COLLECTION", "test_questions")
EMBEDDING_DIM = ingestion_settings.EMBEDDING_DIM
SIMILAR_CANDIDATES = int(os.getenv("SIMILAR_CANDIDATES", "5"))  # closest ones, for the cross-encoder
SIMILAR_MIN_COSINE = float(os.getenv("SIMILAR_MIN_COSINE", "0.6"))
SIMILAR_MIN_SCORE = float(os.getenv("SIMILAR_MIN_SCORE", "0.5"))  # of the cross-encoder; the LLM compares what is left
# Is it the same question? Higher than for the database (REUSE_MIN_SAME), where the query runs again: here
# the user gets the saved answer.
ANSWER_MIN_SAME = float(os.getenv("ANSWER_MIN_SAME", "0.7"))

NAMES_REFRESH_S = float(os.getenv("NAMES_REFRESH_S", "3600"))  # names to hide in stored questions
# The overview of documents, database and conversation that the router and the rewrite get
# (overview.py). Read again after this long, so a new document shows up without a restart.
OVERVIEW_REFRESH_S = float(os.getenv("OVERVIEW_REFRESH_S", "300"))
OVERVIEW_HEADING_DEPTH = int(os.getenv("OVERVIEW_HEADING_DEPTH", "2"))  # section levels below the title
INGESTION_URL = ingestion_settings.INGESTION_URL  # which documents are live, with their descriptions
# Which input flow runs after the guard: "agent" (input_agent.py), or "one_step" (one_step.py), kept
# to compare the two on the same tests.
INPUT_FLOW = os.getenv("INPUT_FLOW", "agent")
# The input agent (input_agent.py): every message after the guard. No time limit, only this many
# calls: if it hasn't finished by then, what is left of the message is discarded with a reply.
INPUT_AGENT_MAX_CALLS = int(os.getenv("INPUT_AGENT_MAX_CALLS", "5"))
INPUT_AGENT_MAX_TOKENS = int(os.getenv("INPUT_AGENT_MAX_TOKENS", "600"))
# Qwen's thinking phase for the agent: off unless tried. It needs room for the thinking itself.
INPUT_AGENT_THINKING = os.getenv("INPUT_AGENT_THINKING", "false").lower() == "true"
INPUT_AGENT_THINKING_TOKENS = int(os.getenv("INPUT_AGENT_THINKING_TOKENS", "2000"))

# Document agent. If the first search gives no answer, the question is written in other words, once,
# and searched again. A passage below the minimum score also counts if enough versions found it.
MAX_CORRECTIONS = int(os.getenv("MAX_CORRECTIONS", "1"))  # new answers after a rejected one
# Qwen's thinking phase for writing the answer: off (on, it took 52 s for one answer on this GPU). It
# needs room for the thinking if turned on. The check of the answer has it off.
ANSWER_THINKING = os.getenv("ANSWER_THINKING", "false").lower() == "true"
ANSWER_THINKING_TOKENS = int(os.getenv("ANSWER_THINKING_TOKENS", "3000"))
ANSWER_MAX_TOKENS = int(os.getenv("ANSWER_MAX_TOKENS", "900"))  # answer with its quotes; its check

# Several answers in one reply (combine.py). Longer ones stay under their headings: writing them all
# again would take long.
COMBINE_MAX_CHARS = int(os.getenv("COMBINE_MAX_CHARS", "3000"))
# Empty: Qwen, and Gemini only if Qwen can't answer, as for every other step. "openrouter": always Gemini.
# On 50 cases of the combine test Qwen got 44 right, Gemini 50: Qwen copied "no answer" without saying for
# which question.
COMBINE_PROVIDER = os.getenv("COMBINE_PROVIDER", "")
COMBINE_MAX_TOKENS = int(os.getenv("COMBINE_MAX_TOKENS", "1200"))
