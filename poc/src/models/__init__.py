"""Model services: embedding, reranker, guard, decision, Qwen and the LLM Gateway."""

import os

# Hugging Face's Xet transfer repeatedly froze mid-download on this setup; plain HTTP doesn't.
# Set here because huggingface_hub reads it once, when it is first imported.
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
