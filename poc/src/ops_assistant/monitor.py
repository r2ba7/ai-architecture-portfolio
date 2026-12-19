"""Measures GPU, RAM and CPU: every 30 seconds into logs.system_metrics, and every second while
an answer is being made, to report the highest use during that answer.

The numbers are of the whole computer. The PoC runs on one; with several, each would run this.
Two answers made at the same time share the same peak.
"""

import asyncio
import logging
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass

import psutil
import pynvml

from .config import settings
from .db import pool

log = logging.getLogger("uvicorn.error")
MB = 1024 * 1024
SAMPLE_INTERVAL_S = 1


@dataclass
class Usage:
    gpu_percent: float | None  # None without an NVIDIA GPU
    gpu_memory_mb: int | None
    cpu_percent: float  # since the previous measurement
    ram_mb: int

    def raise_to(self, other: "Usage") -> None:
        """Keep the higher value of each."""
        for name, value in asdict(other).items():
            current = getattr(self, name)
            if value is not None and (current is None or value > current):
                setattr(self, name, value)


class Monitor:
    def __init__(self) -> None:
        self._gpu = None
        self._peaks: list[Usage] = []  # one per answer being made
        self._task: asyncio.Task[None] | None = None

    def start(self) -> None:
        try:
            pynvml.nvmlInit()
            self._gpu = pynvml.nvmlDeviceGetHandleByIndex(0)
        except pynvml.NVMLError as e:
            log.warning("No GPU measurements: %s", e)
        psutil.cpu_percent()  # the first call only starts the measurement
        self._task = asyncio.create_task(self._run())

    async def stop(self) -> None:
        if self._task:
            self._task.cancel()
            await asyncio.gather(self._task, return_exceptions=True)
            self._task = None
        if self._gpu is not None:
            self._gpu = None
            pynvml.nvmlShutdown()

    def measure(self) -> Usage:
        gpu_percent = gpu_memory_mb = None
        if self._gpu is not None:
            try:
                gpu_percent = float(pynvml.nvmlDeviceGetUtilizationRates(self._gpu).gpu)
                gpu_memory_mb = round(pynvml.nvmlDeviceGetMemoryInfo(self._gpu).used / MB)
            except pynvml.NVMLError as e:
                log.warning("GPU measurement failed: %s", e)
        return Usage(gpu_percent, gpu_memory_mb, psutil.cpu_percent(),
                     round(psutil.virtual_memory().used / MB))

    @contextmanager
    def peak(self) -> Iterator[Usage]:
        """The highest use while the block runs."""
        usage = self.measure()
        self._peaks.append(usage)
        try:
            yield usage
        finally:
            self._peaks = [p for p in self._peaks if p is not usage]

    async def _run(self) -> None:
        loop = asyncio.get_running_loop()
        next_save = loop.time()
        while True:
            try:
                save = loop.time() >= next_save
                if save or self._peaks:
                    usage = self.measure()
                    for peak in self._peaks:
                        peak.raise_to(usage)
                if save:
                    next_save = loop.time() + settings.metrics_interval_s
                    await self._save(usage)
            except Exception:
                log.exception("System metrics could not be saved")  # never let the loop die
            await asyncio.sleep(SAMPLE_INTERVAL_S)

    @staticmethod
    async def _save(usage: Usage) -> None:
        async with pool.connection() as conn:
            await conn.execute(
                "INSERT INTO logs.system_metrics (gpu_percent, gpu_memory_mb, cpu_percent, ram_mb) "
                "VALUES (%(gpu_percent)s, %(gpu_memory_mb)s, %(cpu_percent)s, %(ram_mb)s)",
                asdict(usage))


monitor = Monitor()
