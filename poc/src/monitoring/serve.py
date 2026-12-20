"""Starts the monitoring programs, each with its file in config/. All listen on this computer only.

    Prometheus  9090   collects the numbers of every service every 5 seconds
    Loki        3100   stores what the services print
    Alloy      12345   reads storage/logs/*.log and sends new lines to Loki
    Grafana     3000   dashboards and alerts over Prometheus, Loki and PostgreSQL

Run: uv run prometheus-svc | loki-svc | alloy-svc | grafana-svc
Install them first: uv run python scripts/install_monitoring.py
"""

import os
import subprocess
import sys
from pathlib import Path

from . import settings
from .programs import ALLOY, GRAFANA, LOKI, PROMETHEUS, Program

CONFIG = settings.CONFIG_DIR


def _run(program: Program, *args: str, env: dict[str, str] | None = None, cwd: Path | None = None) -> None:
    if not program.installed:
        sys.exit(f"{program.name} is not installed. Run: uv run python scripts/install_monitoring.py")
    _data(program)
    print(f"Starting {program.name} {program.version}", flush=True)
    sys.exit(subprocess.call([str(program.path), *args], env={**os.environ, **(env or {})}, cwd=cwd))


def _data(program: Program) -> Path:
    folder = settings.DATA_DIR / program.name
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def prometheus() -> None:
    _run(PROMETHEUS,
         f"--config.file={CONFIG / 'prometheus.yml'}",
         f"--storage.tsdb.path={_data(PROMETHEUS)}",
         f"--storage.tsdb.retention.time={settings.KEEP_DAYS}d",
         f"--web.listen-address=127.0.0.1:{settings.PROMETHEUS_PORT}",
         "--log.level=warn")


def loki() -> None:
    _run(LOKI, f"-config.file={CONFIG / 'loki.yml'}", "-config.expand-env=true",
         env={"LOKI_DIR": _data(LOKI).as_posix()})


def alloy() -> None:
    _run(ALLOY, "run", f"--server.http.listen-addr=127.0.0.1:{settings.ALLOY_PORT}",
         f"--storage.path={_data(ALLOY)}", "--disable-reporting", str(CONFIG / "alloy.config"),
         env={"SERVICE_LOGS": settings.LOGS_DIR.as_posix()})


def grafana() -> None:
    missing = [k for k in ("GRAFANA_DB_PASSWORD", "GRAFANA_ADMIN_PASSWORD") if not os.getenv(k)]
    if missing:
        sys.exit(f"{', '.join(missing)} not in .env. Run: uv run python scripts/setup_monitoring_db.py")
    data = _data(GRAFANA)
    _run(GRAFANA, "server", "--homepath", str(GRAFANA.folder), cwd=GRAFANA.folder, env={
        "GF_SERVER_HTTP_ADDR": "127.0.0.1",
        "GF_SERVER_HTTP_PORT": str(settings.GRAFANA_PORT),
        "GF_SECURITY_ADMIN_PASSWORD": os.environ["GRAFANA_ADMIN_PASSWORD"],
        "GF_PATHS_DATA": str(data),
        "GF_PATHS_LOGS": str(data / "log"),
        "GF_PATHS_PROVISIONING": str(CONFIG / "grafana"),
        "GF_DASHBOARDS_DEFAULT_HOME_DASHBOARD_PATH": str(CONFIG / "grafana" / "dashboards" / "assistant.json"),
        "DASHBOARDS_DIR": str(CONFIG / "grafana" / "dashboards"),
        "GF_LOG_MODE": "console",
        "GF_LOG_LEVEL": "warn",
        # Nothing leaves this computer.
        "GF_ANALYTICS_REPORTING_ENABLED": "false",
        "GF_ANALYTICS_CHECK_FOR_UPDATES": "false",
        "GF_ANALYTICS_CHECK_FOR_PLUGIN_UPDATES": "false",
        "GF_NEWS_NEWS_FEED_ENABLED": "false",
        "GF_SECURITY_DISABLE_GRAVATAR": "true",
        "GF_PLUGINS_PREINSTALL_DISABLED": "true",
        "GF_USERS_ALLOW_SIGN_UP": "false",
    })
