"""The models and settings behind a score, as data with versions (data.py).

Read by the test itself, so they are what it was started with. Services that were already running
keep the settings they started with: restart them after a change, before a test.
"""

import hashlib
import json
import os
import re
import subprocess
from pathlib import Path
from types import ModuleType
from typing import Any

import httpx

from chat import settings as chat_settings
from ingestion import settings as ingestion_settings
from models import settings as model_settings
from sql_agent import settings as sql_agent_settings

from . import settings
from .data import Data

MODELS = "models-in-use"
SERVICES: dict[str, ModuleType] = {
    "settings-chat": chat_settings, "settings-sql-agent": sql_agent_settings,
    "settings-ingestion": ingestion_settings, "settings-models": model_settings}

# Secrets, and where things are on this computer: neither changes an answer.
LEFT_OUT = re.compile(r"KEY|PASSWORD|SECRET|CONNINFO|^ROOT$|^DB_|_(URL|PORT|DIR|PATH)$")


def setup() -> list[Data]:
    return [models(), *(_settings_of(name, module) for name, module in SERVICES.items())]


def _settings_of(name: str, module: ModuleType) -> Data:
    values = {k: v for k, v in vars(module).items()
              if k.isupper() and not LEFT_OUT.search(k) and isinstance(v, str | int | float | bool | tuple | list)}
    secrets = [v for k, v in os.environ.items() if re.search("KEY|PASSWORD|SECRET", k) and len(v) > 5]
    lines = [f"{k} = {v!r}" for k, v in sorted(values.items())]
    return Data(name, f"{module.__name__} and .env", [x for x in lines if not any(s in x for s in secrets)])


def models() -> Data:
    m = model_settings
    gguf = _qwen_file()
    lines = [
        f"llm: {m.QWEN_MODEL_NAME}, file {gguf.name}, sha256 {_sha256(gguf)}",
        f"llm server: {_llama_server()}",
        f"llm fallback: {m.OPENROUTER_MODEL_ID}",
        f"embedding: {m.EMBEDDING_MODEL_ID}, revision {_hub_revision(m.EMBEDDING_MODEL_ID)}",
        f"reranker: {m.RERANKER_MODEL_ID}, revision {_hub_revision(m.RERANKER_MODEL_ID)}",
        f"input guard: {m.INPUT_GUARD_MODEL_ID}, revision {m.INPUT_GUARD_REVISION}",
        f"SQL guard: {m.SQL_GUARD_MODEL_ID}, revision {m.SQL_GUARD_REVISION}",
        f"decision: {m.DECISION_MODEL_ID}, revision {m.DECISION_REVISION}",
        f"keywords: {ingestion_settings.BM25_MODEL_ID}",
    ]
    return Data(MODELS, "models/settings.py, .env and the model files", lines)


def _qwen_file() -> Path:
    """The file the running server has loaded. If it isn't running: the one in the settings."""
    try:
        r = httpx.get(f"{model_settings.QWEN_URL}/props", timeout=3)
        return Path(r.raise_for_status().json()["model_path"])
    except (httpx.HTTPError, KeyError, ValueError):
        return Path(model_settings.QWEN_GGUF_PATH)


def _sha256(path: Path) -> str:
    """Read once per file, because that takes seconds: remembered until its size or date changes."""
    if not path.is_file():
        return "unknown, file not found"
    stat = path.stat()
    seen = settings.MLFLOW_DIR.parent / "model-fingerprints.json"
    known: dict[str, Any] = json.loads(seen.read_text(encoding="utf-8")) if seen.is_file() else {}
    key = f"{path}|{stat.st_size}|{stat.st_mtime_ns}"
    if key not in known:
        with path.open("rb") as file:
            known[key] = hashlib.file_digest(file, "sha256").hexdigest()
        seen.parent.mkdir(parents=True, exist_ok=True)
        seen.write_text(json.dumps(known, indent=1), encoding="utf-8")
    return known[key]


def _llama_server() -> str:
    try:
        r = subprocess.run(["llama-server", "--version"], capture_output=True, text=True, timeout=30, check=True)
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    found = re.search(r"build \d+, commit \w+", r.stdout + r.stderr)
    return f"llama.cpp {found.group() if found else 'unknown version'}"


def _hub_revision(model_id: str) -> str:
    """The downloaded version of a model that has no fixed one in the settings."""
    from huggingface_hub.constants import HF_HUB_CACHE

    ref = Path(HF_HUB_CACHE) / f"models--{model_id.replace('/', '--')}" / "refs" / "main"
    return ref.read_text().strip() if ref.is_file() else "unknown"
