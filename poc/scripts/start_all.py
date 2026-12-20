"""Start every service with one command, and stop them all with Ctrl+C.

Each service stays its own process, as in the architecture; this script only starts them in the
right order, waits until each one answers, and watches them. PostgreSQL must be running already.

- Output of each service: storage/logs/<service>.log
- A port that is already in use: nothing is started, and the script says which one it is.
- A service that fails while starting: its last lines are shown and everything is stopped.
- A service that stops later: it is reported, and the others keep running.
- Monitoring (Prometheus, Loki, Alloy, Grafana) starts last, if it is installed. The app works without:
  if one of these can't start, it is reported and everything else keeps running.

Run (from poc/):  uv run python scripts/start_all.py
"""

import os
import shutil
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

from chat import settings as chat_settings
from ingestion import settings as ingestion_settings
from models import settings as model_settings
from monitoring import settings as monitoring_settings
from monitoring.programs import PROGRAMS
from prompt_tracking import settings as prompt_settings
from sql_agent import settings as sql_agent_settings
from vectordb.serve import QDRANT_PORT

POC = Path(__file__).resolve().parents[1]
FRONTEND = POC / "src" / "frontend"
LOGS = POC / "storage" / "logs"
START_TIMEOUT_S = 300  # loading the models can take minutes the first time
CHECK_EVERY_S = 2


@dataclass
class Service:
    name: str
    port: int
    command: list[str]
    path: str = "/health"
    cwd: Path = POC
    optional: bool = False  # the app works without it
    process: subprocess.Popen | None = field(default=None, repr=False)

    @property
    def log(self) -> Path:
        return LOGS / f"{self.name}.log"


def python(target: str) -> list[str]:
    """Command that calls a service's entry point, given as "module:function"."""
    module, function = target.split(":")
    return [sys.executable, "-c", f"from {module} import {function}; {function}()"]


def services() -> list[list[Service]]:
    """Groups in starting order: a group starts when the one before it answers."""
    npm = shutil.which("npm")
    if npm is None:
        sys.exit("npm not found on PATH. Install Node.js to run the page.")
    if not (FRONTEND / "node_modules").is_dir():
        sys.exit(f"The page's packages are missing. Run once: npm install (in {FRONTEND})")
    return [
        [
            Service("qdrant", int(QDRANT_PORT), python("vectordb.serve:run"), "/healthz"),
            Service("prompt-tracking", prompt_settings.PROMPT_TRACKING_PORT,
                    python("prompt_tracking.app:run")),
            Service("embedding", model_settings.EMBEDDING_PORT, python("models.embedding.app:run")),
            Service("qwen", model_settings.QWEN_PORT, python("models.qwen.serve:run")),
            Service("reranker", model_settings.RERANKER_PORT, python("models.reranker.app:run")),
            Service("guard", model_settings.GUARD_PORT, python("models.guard.app:run")),
        ],
        [
            Service("llm-gateway", model_settings.GATEWAY_PORT, python("models.llm_gateway.app:run")),
        ],
        [
            Service("sql-agent", sql_agent_settings.SQL_AGENT_PORT, python("sql_agent.app:run")),
            Service("ingestion", ingestion_settings.INGESTION_PORT, python("ingestion.app:run")),
        ],
        [Service("chat", chat_settings.CHAT_PORT, python("chat.app:run"))],
        [
            Service("backend", 8000, python("ops_assistant:main"), "/openapi.json"),
            Service("frontend", 5173, [npm, "run", "dev", "--", "--port", "5173", "--strictPort"],
                    "/", FRONTEND),
        ],
        *monitoring(),
    ]


def monitoring() -> list[list[Service]]:
    if not all(p.installed for p in PROGRAMS):
        print("Without monitoring. To add it: uv run python scripts/install_monitoring.py", flush=True)
        return []
    s = monitoring_settings
    return [
        [
            Service("prometheus", s.PROMETHEUS_PORT, python("monitoring.serve:prometheus"), "/-/ready", optional=True),
            Service("loki", s.LOKI_PORT, python("monitoring.serve:loki"), "/ready", optional=True),
        ],
        [
            Service("alloy", s.ALLOY_PORT, python("monitoring.serve:alloy"), "/-/ready", optional=True),
            Service("grafana", s.GRAFANA_PORT, python("monitoring.serve:grafana"), "/api/health", optional=True),
        ],
    ]


def stop_children_with_this_process() -> None:
    """Windows: put this process in a job that ends everything in it when this process ends, also
    if the window is closed. The services start their own child processes (llama-server, Node.js),
    which would otherwise stay behind."""
    import ctypes
    from ctypes import wintypes

    class BasicLimits(ctypes.Structure):
        _fields_ = [
            ("PerProcessUserTimeLimit", ctypes.c_int64), ("PerJobUserTimeLimit", ctypes.c_int64),
            ("LimitFlags", wintypes.DWORD), ("MinimumWorkingSetSize", ctypes.c_size_t),
            ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", wintypes.DWORD),
            ("Affinity", ctypes.c_size_t), ("PriorityClass", wintypes.DWORD),
            ("SchedulingClass", wintypes.DWORD),
        ]

    class ExtendedLimits(ctypes.Structure):
        _fields_ = [
            ("BasicLimitInformation", BasicLimits), ("IoInfo", ctypes.c_uint64 * 6),
            ("ProcessMemoryLimit", ctypes.c_size_t), ("JobMemoryLimit", ctypes.c_size_t),
            ("PeakProcessMemoryUsed", ctypes.c_size_t), ("PeakJobMemoryUsed", ctypes.c_size_t),
        ]

    kill_on_close, extended_limit_information = 0x2000, 9
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.CreateJobObjectW.restype = wintypes.HANDLE
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    kernel32.SetInformationJobObject.argtypes = [
        wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    kernel32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]

    limits = ExtendedLimits()
    limits.BasicLimitInformation.LimitFlags = kill_on_close
    job = kernel32.CreateJobObjectW(None, None)  # stays open until this process ends
    if not (job
            and kernel32.SetInformationJobObject(
                job, extended_limit_information, ctypes.byref(limits), ctypes.sizeof(limits))
            and kernel32.AssignProcessToJobObject(job, kernel32.GetCurrentProcess())):
        raise ctypes.WinError(ctypes.get_last_error())


def port_in_use(port: int) -> bool:
    for family, host in ((socket.AF_INET, "127.0.0.1"), (socket.AF_INET6, "::1")):
        with socket.socket(family, socket.SOCK_STREAM) as s:
            s.settimeout(1)
            if s.connect_ex((host, port)) == 0:
                return True
    return False


def answers(service: Service) -> bool:
    try:
        # "localhost", because the page's server listens on IPv6 only
        with urllib.request.urlopen(f"http://localhost:{service.port}{service.path}", timeout=10) as r:
            return r.status == 200
    except (urllib.error.URLError, OSError):
        return False


def start(service: Service) -> None:
    with service.log.open("w", encoding="utf-8") as log:
        service.process = subprocess.Popen(
            service.command, cwd=service.cwd, stdin=subprocess.DEVNULL, stdout=log,
            stderr=subprocess.STDOUT, start_new_session=os.name != "nt",
            env={**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONUTF8": "1"})


def stop(group: list[Service]) -> None:
    """End the services with their child processes. On Windows, the job does it when we exit."""
    if os.name == "nt":
        return
    for service in reversed(group):
        if service.process and service.process.poll() is None:
            os.killpg(service.process.pid, signal.SIGTERM)
    for service in group:
        if service.process:
            try:
                service.process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(service.process.pid, signal.SIGKILL)


def last_lines(service: Service, n: int = 15) -> str:
    lines = service.log.read_text(encoding="utf-8", errors="replace").splitlines()
    return "\n".join(f"    {line}" for line in lines[-n:])


def wait_until_ready(group: list[Service], done: int, total: int) -> int:
    """Returns how many services answer now. Ends the script if one of them can't start."""
    began = time.monotonic()
    waiting = list(group)
    while waiting:
        for service in list(waiting):
            if service.process.poll() is not None:
                print(f"\n{service.name} stopped while starting. Its last lines:\n{last_lines(service)}", flush=True)
                if not service.optional:
                    sys.exit(1)
                waiting.remove(service)
                continue
            if answers(service):
                waiting.remove(service)
                done += 1
                bar = "#" * round(20 * done / total)
                print(f"[{bar:-<20}] {done}/{total}  {service.name} is ready (port {service.port}, "
                      f"{time.monotonic() - began:.0f} s)", flush=True)
        if waiting and time.monotonic() - began > START_TIMEOUT_S:
            for service in waiting:
                print(f"\n{service.name} gave no answer in {START_TIMEOUT_S} s. Its last lines:\n"
                      f"{last_lines(service)}", flush=True)
            if not all(s.optional for s in waiting):
                sys.exit(1)
            break
        if waiting:
            time.sleep(0.5)
    return done


def watch(running: list[Service]) -> None:
    while running:
        time.sleep(CHECK_EVERY_S)
        for service in list(running):
            if service.process.poll() is not None:
                running.remove(service)
                print(f"\n{service.name} stopped (exit code {service.process.returncode}). "
                      f"Its last lines:\n{last_lines(service)}\nThe others keep running.", flush=True)
    print("No service is running any more.")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    groups = services()
    everything = [service for group in groups for service in group]
    if taken := [s for s in everything if port_in_use(s.port)]:
        sys.exit("Nothing was started, because these ports are in use:\n" + "\n".join(
            f"  {s.port} ({s.name})" for s in taken) + "\nStop those programs first.")
    LOGS.mkdir(parents=True, exist_ok=True)
    if os.name == "nt":
        stop_children_with_this_process()
    try:
        done = 0
        for group in groups:
            for service in group:
                start(service)
            done = wait_until_ready(group, done, len(everything))
        print(f"\nOpen http://localhost:5173   Prompts and test scores: {prompt_settings.MLFLOW_URL}   Monitoring: http://localhost:{monitoring_settings.GRAFANA_PORT}   Logs: {LOGS}\nCtrl+C stops everything.", flush=True)
        watch([s for s in everything if s.process.poll() is None])
    except KeyboardInterrupt:
        print("\nStopping everything.")
    finally:
        stop(everything)


if __name__ == "__main__":
    main()
