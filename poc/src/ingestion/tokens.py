"""Token counting with the embedding model's own tokenizer (BGE), so chunk limits are exact."""

from functools import lru_cache

from langchain_text_splitters import RecursiveCharacterTextSplitter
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

# Recursive splitting: paragraph -> line -> sentence -> clause -> word.
SEPARATORS = ["\n\n", "\n", ". ", "? ", "! ", "; ", ", ", " ", ""]


def splitter(budget: int) -> RecursiveCharacterTextSplitter:
    """The one splitter for text over the budget: document chunks, and long messages in the guard."""
    return RecursiveCharacterTextSplitter.from_huggingface_tokenizer(
        tokenizer(),
        chunk_size=budget,
        chunk_overlap=min(settings.CHUNK_OVERLAP_TOKENS, budget // 4),
        separators=SEPARATORS,
        keep_separator="end",  # a sentence keeps its full stop
        add_start_index=True,
    )


def split_text(text: str, budget: int = settings.CHUNK_MAX_TOKENS) -> list[str]:
    """Text as one piece if it fits the budget, else split the same way as document chunks."""
    if count_tokens(text) <= budget:
        return [text]
    return splitter(budget).split_text(text)
