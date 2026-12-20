"""Notices that the graphics card Qwen runs on is gone, e.g. switched off by the laptop's power mode.

llama-server still reports "ok" then, and only stops at the next request. Even when the card comes
back, the running llama-server can't use it any more: it has to be started again.
"""

import pynvml


def card_present() -> bool:
    """Asked anew every time: an open NVML session doesn't notice that a card came back."""
    try:
        pynvml.nvmlInit()
    except pynvml.NVMLError:
        return False
    try:
        pynvml.nvmlDeviceGetMemoryInfo(pynvml.nvmlDeviceGetHandleByIndex(0))
        return True
    except pynvml.NVMLError:
        return False
    finally:
        pynvml.nvmlShutdown()


class CardWatch:
    """Remembers a lost card until llama-server was down, so was started again."""

    def __init__(self) -> None:
        self.seen = False  # without an NVIDIA card there is none to lose
        self.lost = False

    def problem(self, server_up: bool) -> str | None:
        present = card_present()
        self.seen = self.seen or present
        if not server_up:
            self.lost = False
            return None  # the server's own health check says what is wrong
        if self.seen and not present:
            self.lost = True
        return "graphics card lost, start Qwen again" if self.lost else None
