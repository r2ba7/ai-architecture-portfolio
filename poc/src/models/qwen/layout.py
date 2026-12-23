"""How much GPU memory Qwen's cache takes, from the layout in the GGUF file's header.

Qwen3.5 is a hybrid: every `full_attention_interval`-th layer is full attention and keeps a K and
a V vector per token (the KV cache, it grows with the context), the others are linear-attention
(Gated DeltaNet) layers with a recurrent state of a fixed size per sequence. llama-server keeps
the KV cache in f16 (no --cache-type-k/-v is set in serve.py) and the recurrent state in f32.

This build of llama-server doesn't report its cache in /metrics, so it is computed here: only
the header is read, never the weights.
"""

import struct
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import BinaryIO

F16, F32 = 2, 4
_SCALARS = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q",
            11: "<q", 12: "<d"}
_STRING, _ARRAY = 8, 9


@dataclass(frozen=True)
class CacheLayout:
    attention_layers: int
    recurrent_layers: int
    kv_bytes_per_token: int  # K and V of every attention layer
    state_bytes_per_sequence: int  # recurrent state of every linear-attention layer


def _read(f: BinaryIO, fmt: str):
    return struct.unpack(fmt, f.read(struct.calcsize(fmt)))[0]


def _value(f: BinaryIO, kind: int):
    if kind == _STRING:
        return f.read(_read(f, "<Q")).decode("utf-8", "replace")
    if kind == _ARRAY:  # the tokenizer's lists: skipped, not needed here
        item, count = _read(f, "<I"), _read(f, "<Q")
        if item in _SCALARS:
            f.seek(struct.calcsize(_SCALARS[item]) * count, 1)
        else:
            for _ in range(count):
                _value(f, item)
        return None
    return _read(f, _SCALARS[kind])


def header(path: str | Path) -> dict[str, object]:
    """The metadata of a GGUF file (its arrays as None)."""
    with open(path, "rb") as f:
        if f.read(4) != b"GGUF":
            raise ValueError(f"{path} is not a GGUF file")
        _read(f, "<I")  # format version
        _read(f, "<Q")  # number of tensors
        found: dict[str, object] = {}
        for _ in range(_read(f, "<Q")):
            key = f.read(_read(f, "<Q")).decode("utf-8")
            found[key] = _value(f, _read(f, "<I"))
        return found


@cache
def cache_layout(path: str) -> CacheLayout:
    meta = header(path)
    arch = meta["general.architecture"]

    def get(name: str, default: int | None = None) -> int:
        value = meta.get(f"{arch}.{name}", default)
        if value is None:
            raise ValueError(f"{path} has no {arch}.{name}")
        return int(value)

    layers = get("block_count")
    interval = get("full_attention_interval", 1)  # 1: every layer is full attention
    attention = layers // interval
    kv_per_layer = get("attention.head_count_kv") * (
        get("attention.key_length") + get("attention.value_length"))
    state_per_layer = 0
    if attention < layers:  # Gated DeltaNet: a convolution state and a d_state x d_inner matrix
        inner, d_state = get("ssm.inner_size"), get("ssm.state_size")
        conv = (get("ssm.conv_kernel") - 1) * (inner + 2 * get("ssm.group_count") * d_state)
        state_per_layer = conv + d_state * inner
    return CacheLayout(
        attention_layers=attention, recurrent_layers=layers - attention,
        kv_bytes_per_token=attention * kv_per_layer * F16,
        state_bytes_per_sequence=(layers - attention) * state_per_layer * F32)
