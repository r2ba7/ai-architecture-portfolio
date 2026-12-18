"""Token counting with the embedding model's own tokenizer (BGE), so chunk limits are exact."""

from functools import lru_cache

from transformers import AutoTokenizer, PreTrainedTokenizerBase

from . import settings


@lru_cache(maxsize=1)
def tokenizer() -> PreTrainedTokenizerBase:
    tok = AutoTokenizer.from_pretrained(settings.EMBEDDING_MODEL_ID)
    tok.model_max_length = 10**9  # we only count here; silences "sequence too long" warnings
    return tok


def count_tokens(text: str) -> int:
    """Tokens of text without the [CLS]/[SEP] specials."""
    return len(tokenizer().encode(text, add_special_tokens=False))


def truncate(text: str, max_tokens: int) -> str:
    """The longest prefix of text (original casing kept) that fits in max_tokens."""
    enc = tokenizer()(text, add_special_tokens=False, return_offsets_mapping=True)
    offsets = enc["offset_mapping"]
    if len(offsets) <= max_tokens:
        return text
    return text[: offsets[max_tokens - 1][1]]


# The model's limit includes [CLS] and [SEP].
SPECIAL_TOKENS = 2
