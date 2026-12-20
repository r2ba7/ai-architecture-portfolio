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


def find_device(exe: str, name: str) -> str:
    """llama-server's number for the GPU with this name, e.g. Vulkan0."""
    listed = subprocess.run([exe, "--list-devices"], capture_output=True, text=True,
                            encoding="utf-8", errors="replace", timeout=60, check=True).stdout
    devices = re.findall(r"^\s+(\w+): (.+)$", listed, re.MULTILINE)
    for number, description in devices:
        if name.lower() in f"{number}: {description}".lower():
            return number
    sys.exit(f"No GPU named {name!r} (set QWEN_DEVICE in .env). Found:\n{listed}")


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
        "--jinja",  # use the model's own chat template (needed for tool calling)
    ]
    if settings.QWEN_GPU_LAYERS != "0" and settings.QWEN_DEVICE:
        cmd += ["--device", find_device(exe, settings.QWEN_DEVICE)]
    return cmd


def run() -> None:
    cmd = build_command()
    print("Starting:", " ".join(cmd), flush=True)
    sys.exit(subprocess.call(cmd))
