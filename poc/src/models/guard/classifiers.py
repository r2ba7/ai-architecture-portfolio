"""The two guard classifiers: prompt injection (Horizon-Labs guard small) and malicious SQL (SQLQueryShield)."""

from pathlib import Path

import numpy as np
import onnxruntime
import torch
from huggingface_hub import snapshot_download
from tokenizers import Tokenizer
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
)

from .. import settings


class Classifier:
    """Binary text classifier returning the probability of the unsafe class.

    Text longer than the window is scored in overlapping windows and the highest score
    counts, so nothing can hide behind the model's length limit.
    """

    def __init__(self, model: torch.nn.Module, tokenizer, window: int, stride: int) -> None:
        self.model = model.to(settings.GUARD_DEVICE).eval()
        self.tokenizer = tokenizer
        self.window = window
        self.stride = stride  # overlap between windows, in tokens

    @torch.inference_mode()
    def unsafe_score(self, text: str) -> float:
        batch = self.tokenizer(
            text, truncation=True, max_length=self.window, stride=self.stride,
            return_overflowing_tokens=True, padding=True, return_tensors="pt",
        )
        scores = []
        for i in range(0, batch["input_ids"].shape[0], 8):
            out = self.model(
                input_ids=batch["input_ids"][i : i + 8].to(settings.GUARD_DEVICE),
                attention_mask=batch["attention_mask"][i : i + 8].to(settings.GUARD_DEVICE),
            )
            logits = out if isinstance(out, torch.Tensor) else out.logits
            scores.append(torch.softmax(logits.float(), dim=-1)[:, 1])
        return float(torch.cat(scores).max())


class OnnxClassifier:
    """The same for an ONNX model, on the CPU and without PyTorch. Labels: 0 = safe, 1 = unsafe."""

    def __init__(self, folder: Path, model_file: str, window: int, stride: int) -> None:
        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads, options.inter_op_num_threads = settings.INPUT_GUARD_THREADS, 1
        self.session = onnxruntime.InferenceSession(
            str(folder / model_file), options, providers=["CPUExecutionProvider"])
        self.tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
        self.tokenizer.no_padding()
        self.tokenizer.enable_truncation(window, stride=stride)

    def unsafe_score(self, text: str) -> float:
        first = self.tokenizer.encode(text)
        scores = []
        for part in [first, *first.overflowing]:
            logits = self.session.run(["logits"], {
                "input_ids": np.array([part.ids], dtype=np.int64),
                "attention_mask": np.array([part.attention_mask], dtype=np.int64)})[0][0]
            scores.append(1 / (1 + np.exp(logits[0] - logits[1])))  # softmax of two classes
        return float(max(scores))


def load_input_guard() -> OnnxClassifier:
    """Prompt injection and jailbreaks. Reads 2048 tokens at a time, as its model card does.

    Only the weights and the tokenizer are downloaded, at a pinned revision: no code from the repo.
    """
    folder = Path(snapshot_download(
        settings.INPUT_GUARD_MODEL_ID, revision=settings.INPUT_GUARD_REVISION,
        allow_patterns=[settings.INPUT_GUARD_FILE, "tokenizer.json"]))
    return OnnxClassifier(folder, settings.INPUT_GUARD_FILE, window=2048, stride=512)


def load_sql_guard() -> Classifier:
    """Labels: 0 = SAFE, 1 = MALICIOUS. Trained on queries of up to 128 tokens."""
    repo, revision = settings.SQL_GUARD_MODEL_ID, settings.SQL_GUARD_REVISION
    model = AutoModelForSequenceClassification.from_pretrained(repo, revision=revision, dtype=settings.torch_dtype(settings.GUARD_DEVICE))
    tokenizer = AutoTokenizer.from_pretrained(repo, revision=revision)
    return Classifier(model, tokenizer, window=128, stride=32)
