"""The two guard classifiers: prompt injection (PIGuard) and malicious SQL (SQLQueryShield)."""

import torch
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DebertaV2Config,
    DebertaV2ForSequenceClassification,
)

from .. import settings


class PIGuardConfig(DebertaV2Config):
    model_type = "piguard"


class PIGuardModel(DebertaV2ForSequenceClassification):
    """PIGuard's architecture: DeBERTa-v3 with a linear layer on the first token.

    The model repo ships this class as remote code. It is defined here instead, so loading
    the weights never runs code downloaded from the Hub (no trust_remote_code).
    """

    config_class = PIGuardConfig

    def __init__(self, config: PIGuardConfig) -> None:
        super().__init__(config)
        self.classifier = torch.nn.Linear(config.hidden_size, config.num_labels)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        hidden = self.deberta(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        return self.classifier(hidden[:, 0, :])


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


def load_input_guard() -> Classifier:
    """Labels: 0 = benign, 1 = injection."""
    repo, revision = settings.PIGUARD_MODEL_ID, settings.PIGUARD_REVISION
    config = PIGuardConfig.from_pretrained(repo, revision=revision)
    model, info = PIGuardModel.from_pretrained(
        repo, revision=revision, config=config, dtype=settings.torch_dtype(settings.GUARD_DEVICE), output_loading_info=True
    )
    # A silently re-initialized layer would turn the guard into a coin toss.
    if missing := [k for k in info["missing_keys"] if not k.startswith("pooler.")]:
        raise RuntimeError(f"PIGuard weights are incomplete: {missing}")
    # The repo's model type is unknown to AutoTokenizer, hence the explicit config.
    tokenizer = AutoTokenizer.from_pretrained(repo, revision=revision, config=config)
    return Classifier(model, tokenizer, window=512, stride=64)


def load_sql_guard() -> Classifier:
    """Labels: 0 = SAFE, 1 = MALICIOUS. Trained on queries of up to 128 tokens."""
    repo, revision = settings.SQL_GUARD_MODEL_ID, settings.SQL_GUARD_REVISION
    model = AutoModelForSequenceClassification.from_pretrained(repo, revision=revision, dtype=settings.torch_dtype(settings.GUARD_DEVICE))
    tokenizer = AutoTokenizer.from_pretrained(repo, revision=revision)
    return Classifier(model, tokenizer, window=128, stride=32)
