"""Ingestion Service settings, read from the repo-root .env.

Everything is overridable by environment variable; defaults suit the local PoC.
"""

import os
from pathlib import Path

from dotenv import load_dotenv

from models import settings as model_settings

ROOT = Path(__file__).resolve().parents[3]  # repo root
POC_DIR = ROOT / "poc"
load_dotenv(ROOT / ".env")

# Service
INGESTION_PORT = int(os.getenv("INGESTION_PORT", "8004"))
INGESTION_URL = os.getenv("INGESTION_URL", f"http://127.0.0.1:{INGESTION_PORT}")

# PostgreSQL (document registry). Same limited app role as the Backend.
DB_HOST = os.getenv("DB_HOST", "localhost")
DB_PORT = int(os.getenv("DB_PORT", "5432"))
DB_NAME = os.getenv("DB_NAME", "ops_assistant")
DB_USER = os.getenv("DB_USER", "ops_app")
DB_PASSWORD = os.environ["APP_DB_PASSWORD"]
DB_CONNINFO = (
    f"host={DB_HOST} port={DB_PORT} dbname={DB_NAME} user={DB_USER} password={DB_PASSWORD}"
)

# Object storage (local folder; same interface could be backed by S3/MinIO later)
STORAGE_DIR = Path(os.getenv("STORAGE_DIR", str(POC_DIR / "storage")))

# Vector DB (Qdrant server)
QDRANT_URL = os.getenv("QDRANT_URL", "http://127.0.0.1:6333")
CHUNKS_COLLECTION = os.getenv("CHUNKS_COLLECTION", "doc_chunks")
DESCRIPTIONS_COLLECTION = os.getenv("DESCRIPTIONS_COLLECTION", "doc_descriptions")
BM25_VECTOR = "bm25"  # name of the keyword vector in CHUNKS_COLLECTION

# Keyword search (BM25 through fastembed; runs in-process on the CPU)
BM25_MODEL_ID = os.getenv("BM25_MODEL_ID", "Qdrant/bm25")
# How many times a node's own heading counts. On the sample documents, 3 put the right
# section first for 93 of 102 section titles, against 83 without extra weight.
BM25_HEADING_WEIGHT = int(os.getenv("BM25_HEADING_WEIGHT", "3"))
FASTEMBED_CACHE_DIR = Path(os.getenv("FASTEMBED_CACHE_DIR", str(Path.home() / ".cache" / "fastembed")))

# Model services
EMBEDDING_URL = os.getenv("EMBEDDING_URL", f"http://127.0.0.1:{model_settings.EMBEDDING_PORT}")
EMBEDDING_MODEL_ID = model_settings.EMBEDDING_MODEL_ID  # also used for the tokenizer
EMBEDDING_DIM = int(os.getenv("EMBEDDING_DIM", "768"))
EMBEDDING_MAX_TOKENS = int(os.getenv("EMBEDDING_MAX_TOKENS", "512"))  # model limit, incl. [CLS]/[SEP]
EMBEDDING_BATCH_SIZE = int(os.getenv("EMBEDDING_BATCH_SIZE", "8"))  # small: progress updates per batch
GATEWAY_URL = os.getenv("GATEWAY_URL", f"http://127.0.0.1:{model_settings.GATEWAY_PORT}")
HTTP_TIMEOUT_S = float(os.getenv("INGESTION_HTTP_TIMEOUT_S", "180"))

# Upload validation
MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "25"))
MAX_UPLOAD_BYTES = MAX_UPLOAD_MB * 1024 * 1024

# Parsing (Docling layout + PyMuPDF font/link signals)
# CPU on purpose: Docling's default picks the GPU, whose memory is kept for the LLM and router.
DOCLING_DEVICE = os.getenv("DOCLING_DEVICE", "cpu")
HEADING_MAX_WORDS = int(os.getenv("HEADING_MAX_WORDS", "14"))
# Tagged-PDF heading tags (H1-H6) as the first heading-level signal. Off: on the sample
# documents the authors' tags gave worse parents than bookmarks/font sizes.
USE_STRUCT_TAGS = os.getenv("USE_STRUCT_TAGS", "false").lower() in {"1", "true", "yes"}
# Font sizes (pt) closer than this count as one size.
FONT_SIZE_TOLERANCE = float(os.getenv("FONT_SIZE_TOLERANCE", "0.6"))

# Chunking (lengths in embedding-model tokens)
CHUNK_MAX_TOKENS = int(os.getenv("CHUNK_MAX_TOKENS", "350"))
CHUNK_OVERLAP_TOKENS = int(os.getenv("CHUNK_OVERLAP_TOKENS", "40"))

# Description (document map sent to the LLM)
DESCRIPTION_INTRO_TOKENS = int(os.getenv("DESCRIPTION_INTRO_TOKENS", "500"))
DESCRIPTION_MAX_OUTPUT_TOKENS = int(os.getenv("DESCRIPTION_MAX_OUTPUT_TOKENS", "300"))
