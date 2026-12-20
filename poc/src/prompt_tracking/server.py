"""Starts and stops MLflow's own server: its page, and the database behind it (SQLite)."""

import os
import subprocess
import sys
import time

import httpx
import psutil

from . import settings


def answers() -> bool:
    try:
        return httpx.get(f"{settings.MLFLOW_URL}/health", timeout=2).is_success
    except httpx.HTTPError:
        return False


def start() -> subprocess.Popen | None:
    """Returns when it answers. None if one was running already, which is then used."""
    if answers():
        return None
    settings.MLFLOW_DIR.mkdir(parents=True, exist_ok=True)
    folder = settings.MLFLOW_DIR.as_posix()
    process = subprocess.Popen(
        [sys.executable, "-m", "mlflow", "server", "--host", "127.0.0.1",
         "--port", str(settings.MLFLOW_PORT), "--workers", "1",
         "--backend-store-uri", f"sqlite:///{folder}/mlflow.db",
         "--artifacts-destination", f"{settings.MLFLOW_DIR.as_uri()}/artifacts"],
        stdin=subprocess.DEVNULL,
        env={**os.environ, "MLFLOW_DISABLE_TELEMETRY": "true", "MLFLOW_DISABLE_AGENT_HINT": "1",
             "MLFLOW_SERVER_ENABLE_JOB_EXECUTION": "false"})
    deadline = time.monotonic() + settings.MLFLOW_START_TIMEOUT_S
    while not answers():
        if process.poll() is not None:
            raise RuntimeError(f"MLflow stopped while starting (exit code {process.returncode})")
        if time.monotonic() > deadline:
            stop(process)
            raise RuntimeError(f"MLflow gave no answer in {settings.MLFLOW_START_TIMEOUT_S:.0f} s")
        time.sleep(0.5)
    return process


def stop(process: subprocess.Popen | None) -> None:
    """With its child processes. Nothing to do for a server that was running before."""
    if process is None or process.poll() is not None:
        return
    main = psutil.Process(process.pid)
    family = [*main.children(recursive=True), main]
    for p in family:
        try:
            p.terminate()
        except psutil.NoSuchProcess:
            pass
    _, alive = psutil.wait_procs(family, timeout=10)
    for p in alive:
        p.kill()
