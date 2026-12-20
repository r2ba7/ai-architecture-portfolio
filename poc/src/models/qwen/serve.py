"""Self-hosted Qwen: starts llama.cpp's llama-server with the quantized GGUF model.

llama-server exposes an OpenAI-compatible API (/v1/chat/completions) and GET /health.

Run: uv run qwen-svc   (port 8080)
"""

import re
import shutil
import subprocess
import sys
from pathlib import Path

from .. import settings


def find_device(exe: str, wanted: str) -> str | None:
    """llama-server's number for the GPU to use, e.g. Vulkan0, looked up at every start because the
    numbers can change. None: there is no GPU.

    wanted: "auto" or a part of the GPU's name. Auto prefers a GPU with its own memory, because one
    inside the processor uses the normal RAM and is many times slower. Of several, the one with the
    most free memory.
    """
    listed = subprocess.run([exe, "--list-devices"], capture_output=True, text=True,
                            encoding="utf-8", errors="replace", timeout=60, check=True).stdout
    found = re.findall(r"^\s+(\w+): (.+) \(\d+ MiB, (\d+) MiB free\)$", listed, re.MULTILINE)
    if wanted.lower() != "auto":
        found = [d for d in found if wanted.lower() in d[1].lower()]
        if not found:
            sys.exit(f"No GPU named {wanted!r} (QWEN_DEVICE in .env). Found:\n{listed}")
    if not found:
        return None
    integrated = integrated_gpus()
    number, name, free = max(found, key=lambda d: (d[1].strip() not in integrated, int(d[2])))
    print(f"GPU: {name} ({free} MiB free)", flush=True)
    return number


def integrated_gpus() -> set[str]:
    """Names of the GPUs inside the processor, from the Vulkan tool that comes with the graphics
    driver. Empty if it isn't there: then only the free memory counts."""
    exe = shutil.which("vulkaninfo")
    if not exe:
        return set()
    try:
        listed = subprocess.run([exe, "--summary"], capture_output=True, text=True,
                                encoding="utf-8", errors="replace", timeout=60, check=True).stdout
    except (OSError, subprocess.SubprocessError):
        return set()
    return {name.strip() for kind, name in re.findall(
        r"deviceType\s*=\s*(\w+)\s+deviceName\s*=\s*(.+)", listed) if "INTEGRATED" in kind}


def build_command() -> list[str]:
    exe = shutil.which("llama-server")
    if not exe:
        sys.exit("llama-server not found on PATH. Install llama.cpp (e.g. winget install ggml.llamacpp).")
    if not Path(settings.QWEN_GGUF_PATH).is_file():
        sys.exit(f"Model file not found: {settings.QWEN_GGUF_PATH} (set QWEN_GGUF_PATH in .env)")
    cmd = [
        exe,
        "--model", settings.QWEN_GGUF_PATH,
        "--alias", settings.QWEN_MODEL_NAME,
        "--host", "127.0.0.1",
        "--port", str(settings.QWEN_PORT),
        "--ctx-size", settings.QWEN_CTX_SIZE,
        "--n-gpu-layers", settings.QWEN_GPU_LAYERS,
        "--metrics",  # numbers for Prometheus
        "--jinja",  # use the model's own chat template (needed for tool calling)
    ]
    if settings.QWEN_GPU_LAYERS != "0":
        device = find_device(exe, settings.QWEN_DEVICE)
        if device:
            cmd += ["--device", device]
        else:
            print("No GPU found: Qwen runs on the processor, which is much slower.", flush=True)
    return cmd


def run() -> None:
    cmd = build_command()
    print("Starting:", " ".join(cmd), flush=True)
    sys.exit(subprocess.call(cmd))
