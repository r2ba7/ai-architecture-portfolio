"""Progress bar and status for the measurement scripts.

    [#########-----------]  29/63  46%  27 ok, 2 failed  14:20 passed, about 16:50 left  now: ...

Printed as whole lines, so it also works in a log. The latest one is always in
storage/progress.txt, to follow a run from another terminal (PowerShell, from poc/):

    while ($true) { Clear-Host; Get-Content storage/progress.txt; Start-Sleep 2 }
"""

import time
from pathlib import Path

STATUS_FILE = Path(__file__).resolve().parents[1] / "storage" / "progress.txt"
WIDTH = 20
PRINT_EVERY_S = 2.0  # quick checks would fill the screen otherwise


class Progress:
    def __init__(self, name: str, total: int) -> None:
        self.name, self.total, self.done = name, total, 0
        self._start = time.monotonic()
        self._printed = float("-inf")

    def step(self, item: str, failed: int = 0) -> None:
        """Call before each item, with the number of failures so far."""
        self._show(f"now: {' '.join(item.split())[:60]}", failed)
        self.done += 1

    def finish(self, failed: int = 0) -> None:
        self.done = self.total
        self._printed = float("-inf")
        self._show("finished", failed)

    def _show(self, what: str, failed: int) -> None:
        passed = time.monotonic() - self._start
        filled = round(WIDTH * self.done / self.total) if self.total else WIDTH
        left = ""
        if 0 < self.done < self.total:
            left = f", about {_clock(passed / self.done * (self.total - self.done))} left"
        line = (f"{self.name} [{'#' * filled}{'-' * (WIDTH - filled)}] {self.done}/{self.total} "
                f"{self.done / max(self.total, 1):.0%}  {self.done - failed} ok, {failed} failed  "
                f"{_clock(passed)} passed{left}  {what}")
        try:
            STATUS_FILE.parent.mkdir(parents=True, exist_ok=True)
            STATUS_FILE.write_text(line + "\n", encoding="utf-8")
        except OSError:
            pass  # e.g. open in an editor: the status must never stop a measurement
        if time.monotonic() - self._printed >= PRINT_EVERY_S:
            self._printed = time.monotonic()
            print(line, flush=True)


def _clock(seconds: float) -> str:
    return f"{int(seconds) // 60:02d}:{int(seconds) % 60:02d}"
