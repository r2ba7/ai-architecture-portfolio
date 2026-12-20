"""Settings of the monitoring programs, read from the repo-root .env.

The ports are also in config/prometheus.yml, config/alloy.config and config/grafana: change both.
"""

import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[3]
load_dotenv(ROOT / ".env")

CONFIG_DIR = Path(__file__).resolve().parent / "config"
MONITORING_DIR = Path(os.getenv("MONITORING_DIR", str(ROOT / "poc" / "storage" / "monitoring")))
PROGRAMS_DIR = MONITORING_DIR / "programs"
DATA_DIR = MONITORING_DIR / "data"
LOGS_DIR = ROOT / "poc" / "storage" / "logs"  # written by scripts/start_all.py

PROMETHEUS_PORT = 9090
LOKI_PORT = 3100
GRAFANA_PORT = 3000
ALLOY_PORT = 12345
KEEP_DAYS = int(os.getenv("MONITORING_KEEP_DAYS", "15"))  # of Prometheus; Loki: config/loki.yml
