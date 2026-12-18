"""Vector DB: starts the Qdrant server binary (REST on 6333, gRPC on 6334).

The binary comes from Qdrant's GitHub releases (qdrant-x86_64-pc-windows-msvc.zip)
and lives in poc/qdrant/bin/; data goes to poc/qdrant/storage/ (both gitignored).

Run: uv run vectordb-svc
"""

import os
import subprocess
import sys
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[3]
load_dotenv(ROOT / ".env")

QDRANT_DIR = Path(os.getenv("QDRANT_DIR", str(ROOT / "poc" / "qdrant")))
QDRANT_BIN = Path(os.getenv("QDRANT_BIN", str(QDRANT_DIR / "bin" / "qdrant.exe")))
QDRANT_HOST = os.getenv("QDRANT_HOST", "127.0.0.1")
QDRANT_PORT = os.getenv("QDRANT_PORT", "6333")


def run() -> None:
    if not QDRANT_BIN.is_file():
        sys.exit(
            f"Qdrant binary not found: {QDRANT_BIN}\n"
            "Download it from https://github.com/qdrant/qdrant/releases (Windows zip) "
            "or set QDRANT_BIN in .env."
        )
    env = {
        **os.environ,
        # Qdrant reads its config from QDRANT__SECTION__KEY variables.
        "QDRANT__SERVICE__HOST": QDRANT_HOST,
        "QDRANT__SERVICE__HTTP_PORT": QDRANT_PORT,
        "QDRANT__STORAGE__STORAGE_PATH": str(QDRANT_DIR / "storage"),
        "QDRANT__STORAGE__SNAPSHOTS_PATH": str(QDRANT_DIR / "snapshots"),
        "QDRANT__TELEMETRY_DISABLED": "true",
    }
    print(f"Starting Qdrant {QDRANT_BIN} on {QDRANT_HOST}:{QDRANT_PORT}", flush=True)
    sys.exit(subprocess.call([str(QDRANT_BIN)], env=env, cwd=QDRANT_DIR))
