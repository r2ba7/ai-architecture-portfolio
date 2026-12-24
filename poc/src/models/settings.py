"""Shared settings for the model services, read from the repo-root .env.

Swapping a model is a one-line change: set the matching *_MODEL_ID / path in .env
(or change the default here).
"""

import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[3]
load_dotenv(ROOT / ".env")



def torch_dtype(device: str) -> str:
    """Half precision on the GPU (half the memory); CPUs are slow at it."""
    return "float16" if device.startswith("cuda") else "float32"


# Embedding Service
EMBEDDING_DEVICE = os.getenv("EMBEDDING_DEVICE", "cpu")  # or "cuda"
EMBEDDING_MODEL_ID = os.getenv("EMBEDDING_MODEL_ID", "BAAI/bge-base-en-v1.5")
EMBEDDING_QUERY_PREFIX = os.getenv(
    "EMBEDDING_QUERY_PREFIX", "Represent this sentence for searching relevant passages: "
)
EMBEDDING_PORT = int(os.getenv("EMBEDDING_PORT", "8001"))

# Reranker Service
RERANKER_DEVICE = os.getenv("RERANKER_DEVICE", "cuda")  # or "cpu"
RERANKER_MODEL_ID = os.getenv("RERANKER_MODEL_ID", "BAAI/bge-reranker-base")
RERANKER_PORT = int(os.getenv("RERANKER_PORT", "8002"))

# Self-hosted Qwen (llama.cpp llama-server, OpenAI-compatible API)
QWEN_GGUF_PATH = os.getenv("QWEN_GGUF_PATH", r"E:\Projects\stockastic\models\Qwen3.5-4B-Q4_K_M.gguf")
QWEN_MODEL_NAME = os.getenv("QWEN_MODEL_NAME", "qwen3.5-4b")
QWEN_PORT = int(os.getenv("QWEN_PORT", "8080"))
QWEN_URL = os.getenv("QWEN_URL", f"http://127.0.0.1:{QWEN_PORT}")
QWEN_GPU_LAYERS = os.getenv("QWEN_GPU_LAYERS", "99")  # 0 = CPU only
# "auto" picks the best GPU at every start (qwen/serve.py). Or a part of a GPU's name, to force one.
QWEN_DEVICE = os.getenv("QWEN_DEVICE", "auto")
QWEN_CTX_SIZE = os.getenv("QWEN_CTX_SIZE", "8192")

# Fallback: OpenRouter
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "")
OPENROUTER_URL = os.getenv("OPENROUTER_URL", "https://openrouter.ai/api/v1")
OPENROUTER_MODEL_ID = os.getenv("OPENROUTER_MODEL_ID", "google/gemini-3.1-flash-lite")

# Guard Service: prompt injection on user messages. Generated SQL has no model check (removed 2026-12-23:
# SQLQueryShield blocked a third of correct queries and missed tautologies; sqlglot + PostgreSQL block it).
# Revisions are pinned, so a changed upstream repo can't silently change a security check.
# Input guard: its 8-bit ONNX file, run without PyTorch. Chosen over PIGuard and Fortress-XS on
# evals/sources/guard_messages.jsonl (evals/scripts/compare_guards.py, storage/logs/compare-guards.txt).
INPUT_GUARD_MODEL_ID = os.getenv("INPUT_GUARD_MODEL_ID", "Horizon-Labs/prompt-injection-guard-small")
INPUT_GUARD_REVISION = os.getenv("INPUT_GUARD_REVISION", "e06f9626dc214338093993e1ac7a6bc687b1a555")  # v2.7.2
INPUT_GUARD_FILE = os.getenv("INPUT_GUARD_FILE", "onnx/model_quantized.onnx")
INPUT_GUARD_THREADS = int(os.getenv("INPUT_GUARD_THREADS", "4"))
GUARD_THRESHOLD = float(os.getenv("GUARD_THRESHOLD", "0.5"))  # unsafe from this score up
GUARD_DEVICE = os.getenv("GUARD_DEVICE", "cpu")  # or "cuda"; for Classifier in evals/scripts/compare_guards.py
GUARD_PORT = int(os.getenv("GUARD_PORT", "8006"))

# Decision Service (GPU): answers typed questions with probabilities, used to route messages
DECISION_MODEL_ID = os.getenv("DECISION_MODEL_ID", "manjunathshiva/opendecider-nano")
DECISION_REVISION = os.getenv("DECISION_REVISION", "1e1f0a7322e446c5ae9bbe840df11680f18a752a")
DECISION_DEVICE = os.getenv("DECISION_DEVICE", "cuda")
DECISION_DTYPE = os.getenv("DECISION_DTYPE", "bfloat16")  # half the GPU memory of float32
DECISION_PORT = int(os.getenv("DECISION_PORT", "8007"))
DECISION_URL = os.getenv("DECISION_URL", f"http://127.0.0.1:{DECISION_PORT}")
# Fallback decision model on OpenRouter
OPENROUTER_DECISION_MODEL_ID = os.getenv("OPENROUTER_DECISION_MODEL_ID", "typesafe/jev-1.14")

# Gateways, one service each: LLMs (GATEWAY_*) and decision models
DECISION_GATEWAY_PORT = int(os.getenv("DECISION_GATEWAY_PORT", "8009"))
GATEWAY_PORT = int(os.getenv("GATEWAY_PORT", "8003"))
GATEWAY_HEALTH_INTERVAL_S = float(os.getenv("GATEWAY_HEALTH_INTERVAL_S", "10"))
GATEWAY_TIMEOUT_S = float(os.getenv("GATEWAY_TIMEOUT_S", "120"))
