"""Settings of the prompt tracking service (prompts, data and test scores), read from the repo-root .env."""

import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[3]
load_dotenv(ROOT / ".env")

PROMPT_TRACKING_PORT = int(os.getenv("PROMPT_TRACKING_PORT", "8010"))
PROMPT_TRACKING_URL = os.getenv("PROMPT_TRACKING_URL", f"http://127.0.0.1:{PROMPT_TRACKING_PORT}")

# MLflow's own server, with its page. Started by this service.
MLFLOW_PORT = int(os.getenv("MLFLOW_PORT", "5000"))
MLFLOW_URL = os.getenv("MLFLOW_URL", f"http://127.0.0.1:{MLFLOW_PORT}")
MLFLOW_DIR = Path(os.getenv("MLFLOW_DIR", str(ROOT / "poc" / "storage" / "mlflow")))
MLFLOW_START_TIMEOUT_S = float(os.getenv("MLFLOW_START_TIMEOUT_S", "120"))

# Data whose versions are kept (data.py). Read with the Backend's limited database account.
EVALS_DIR = Path(os.getenv("EVALS_DIR", str(ROOT / "poc" / "evals")))
DB_HOST = os.getenv("DB_HOST", "localhost")
DB_PORT = int(os.getenv("DB_PORT", "5432"))
DB_NAME = os.getenv("DB_NAME", "ops_assistant")
DB_USER = os.getenv("DB_USER", "ops_app")
DB_PASSWORD = os.environ["APP_DB_PASSWORD"]

LOOKUP_TIMEOUT_S = float(os.getenv("PROMPT_LOOKUP_TIMEOUT_S", "2"))
DATA_TIMEOUT_S = float(os.getenv("DATA_VERSION_TIMEOUT_S", "60"))
LOOKUP_EVERY_S = float(os.getenv("PROMPT_LOOKUP_EVERY_S", "60"))  # at most, for unknown prompts
