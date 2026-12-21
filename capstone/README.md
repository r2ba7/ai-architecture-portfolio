# Operations Assistant — Capstone design record

What is designed, built and measured so far, and what is still open. This is the source for the architecture document, the slides and the demos. The full details of each part are in [poc/README.md](../poc/README.md).

Domain: **Internal Operations Assistant**: policy Q&A over company documents, plus read-only order lookups in the Northwind database. Three actors: Admin, Employee, Customer.

## Status

| Part | Status |
|---|---|
| Data sources | Done |
| Offline ingestion (batch) | Done |
| Model services and where they run | Done |
| LLM Gateway and Decision Gateway, with fallbacks | Done |
| Embedding and reranker services | Done |
| Document agent | Done: final design below |
| SQL agent | Built and measured; the broad-question test is not finished |
| Conversations, memory, feedback, logs, judge, monitoring, versions | Built (see poc/README.md, 4.10–4.12) |
| Input flow (guard → understand → route → clarify) | **Not finished** |
| Online retrieval as a whole (the full path of a user's message) | **Not finished**: it depends on the input flow |

## 1. Data sources

| Source | What | Licence | Who may read it |
|---|---|---|---|
| Northwind database (SQLite, loaded into PostgreSQL) | customers, orders, products, suppliers, shippers, employees | MIT | staff: all rows; a customer: only their own rows |
| OpenGov HR Manual (PDF) | leave, pay, expenses, travel, conduct | CC0 1.0 | staff |
| GitLab Acceptable Use Policy (PDF) | devices, accounts, file sharing, security | CC BY-SA 4.0 | staff |
| GitLab Data Classification Standard (PDF) | data classes and how to handle them | CC BY-SA 4.0 | staff |
| Stripe Shop Terms of Use (PDF) | returns, refunds, shipping, disputes | CC BY 4.0 | everyone, customers too |

Origins and licences: [poc/src/data/sources.csv](../poc/src/data/sources.csv). Northwind's newest order (28 Oct 2023) is treated as "today" for date rules.

## 2. Models and where they run

Every model is its own service with a health check. On the PoC laptop (RTX 3060, 6 GB) the GPU holds Qwen and the reranker (about 5.3 GB); the rest runs on the CPU.

| Service | Model | Device | Used for |
|---|---|---|---|
| Qwen (llama.cpp) | Qwen3.5-4B, Q4_K_M, 8k context | GPU | every LLM step |
| Embedding | BAAI/bge-base-en-v1.5, 768 dimensions | CPU | ingestion and search: one model version for both |
| Reranker | BAAI/bge-reranker-base (cross-encoder) | GPU, fp16 | ordering the search results |
| Guard | Horizon-Labs prompt-injection-guard-small (8-bit ONNX), SQLQueryShield | CPU | prompt injection in messages, malicious SQL |
| Decision (off) | OpenDecider-nano | GPU | was the router; Qwen with one letter is better (259/271 against 232) |

Model revisions are pinned. Swapping a model is a setting (`*_MODEL_ID`).

## 3. Gateways and fallbacks

- **LLM Gateway** (`POST /v1/chat/completions`): Qwen first, **Gemini (gemini-3.1-flash-lite) on OpenRouter** as the fallback. It checks every provider's health every few seconds, and a failed call to Qwen fails over at once. The `X-LLM-Provider` header says who answered; any call to OpenRouter raises an alert in Grafana.
- **Decision Gateway** (`POST /v1/decisions`): OpenDecider-nano, then Jev on OpenRouter. Off: not used now.
- **No gateway** for the embedding, reranker and guard services: they have no other provider. The caller checks their health. If the guard is down, nothing passes.
- **Lost GPU:** the gateway notices when Qwen's graphics card is lost and marks Qwen unhealthy ("start Qwen again"). The reranker then answers 503 until it is restarted.
- The judge asks Qwen directly, never the fallback, so no saved conversation leaves the computer.

## 4. Offline ingestion (batch)

Admins upload PDFs; the Ingestion Service makes them searchable. Details: poc/README.md, section 4.

1. **Health gate:** database, embedding service, LLM Gateway, vector DB and storage must all answer, or nothing starts.
2. **Upload → preview:** the PDF is checked, stored and parsed, and Qwen writes a 2–4 sentence description from a map of the document (title, heading tree, first ~500 tokens). The admin edits it and picks the audience: `staff` or `all`.
3. **Parse:** Docling for layout, PyMuPDF for fonts and bookmarks. Heading levels come from bookmarks, else font sizes, else numbering. Only the structure is kept; navigation, page headers and footers, icons and tag links are dropped. Links become plain-text links.
4. **Normalize:** NFKC, quotes, dashes, invisible characters, hyphenation, whitespace.
5. **Chunk:** a section that fits stays one chunk; larger ones are split recursively (paragraph → line → sentence → clause → word), at most 350 BGE tokens with ~40 overlap. Each chunk is embedded with its heading path, within 512 tokens.
6. **Index:** dense vectors for chunks; BM25 for every level (chunk, section, document title), with a node's own heading counted 3 times. Qdrant holds vectors and ids only; the text is in object storage.
7. **Versions:** a changed file is a new version that goes live when it is done; the old one's vectors are removed. Same file → skipped, unless re-ingesting is forced.
8. **Checks:** `verify_ingestion.py` re-scans every chunk and compares every line of the PDF with what was stored.

## 5. Document agent (final design)

The order of steps is fixed in code; the LLM only fills each step in. **2 LLM calls per question.**

```
search → top 5 by rank → write the answer → verify → reply
                              |
                              +-- the sources don't answer it → "not in the documents"
```

1. **Search** (no LLM): dense and BM25 in parallel (20 each), filtered by the user's audience inside the vector DB → reciprocal rank fusion → the cross-encoder orders the best 10 → **the top 5 by rank go to the writer, always**. Between a section and a chunk inside it, the better one wins.
2. **Neighbours:** a winning chunk brings the chunk on each side of it, only if the cross-encoder scores that neighbour against the winning chunk at 0.005 or more.
3. **Write** (1 call, reasoning off): the writer judges the sources itself (`found`) and writes the answer with quotes and citations. If they don't answer the question, the reply is the fixed "not in the documents" text and nothing else runs.
4. **Code checks:** a citation stays only if its quote is really in that source; every number must come from the sources, the question or the writer's own calculation.
5. **Verify** (1 call, reasoning off): true or false, does the answer fit the question and the sources? False, or a number problem from step 4: the answer is still given, with "Note: an automatic check could not confirm this answer."

**Why always top 5:** on 111 answerable questions the reranker puts the right chunk first for 90% and in the top 5 for 96% (MRR@10 0.93). Its scores are tiny, though (the right chunk scored as low as 0.0001), so the old threshold of 0.005 kept the right chunk for only 85%. The ranking is good; the score scale isn't. So the model stays, and the rank decides.

**Why no rewrite:** to keep the load down. Measured with the rewrite on, it ran for 24 of 152 messages, made each about 6 s slower, and added 3 answers.

### Results (152 messages in 25 realistic conversations, `scripts/test_document_chats.py`)

| Version | Right | Median time | Notes |
|---|---|---|---|
| Old workflow (verify sources, rewrite, correction round) | 142 | 11.2 s | 5.3 LLM calls per message: too heavy for the shared GPU |
| Score threshold 0.005, rewrite with votes | 127 | 7.2 s | |
| Threshold, rewrite fused by RRF, top 3 | 124 | 8.3 s | |
| **Top 5 by rank, writer's "not found" retried once with a rewrite** | **134** | 10.1 s | all 22 questions without an answer refused |
| Final design: the same without the rewrite | about 131 (not run: the 3 answers the rewrite added drop out) | lower | |

The misses are mostly from the input flow (questions asked back, taken for small talk, or rewritten wrongly), not from the search.

### How to refine it later (built, switched off)

1. **Top K above a threshold instead of always top K** (`SCORE_THRESHOLD=true`): fewer sources for the writer, so faster and fewer tokens. It needs a threshold set for this reranker on more questions; 0.0005–0.001 kept 93–95% of the right chunks.
2. **Rewrite the question when nothing is found** (`REWRITE=true`): the LLM writes the question in 4 other ways, each is searched, the results are fused by RRF and the top 5 go to the writer once more.
3. **Fine-tune or swap the cross-encoder** only if the ranking itself gets worse on new questions: today the ranking is good, and only its scores are badly scaled.

## 6. Input flow (not finished)

Guard → understand the message with the memory → split it into questions → route each (documents, orders, the conversation, other) → ask back if a question is incomplete.

- **Now:** one structured LLM call (`one_step`), plus a code handshake: a short reply that names what we asked for ("Chai", "order 10248") is filled into the open question without an LLM call. The router service stays.
- **Measured on 100 realistic messages:** one call + handshake 79/100, the call takes 1.9 s median (3.2 s max). An input agent with tools: 73 with reasoning off; 86 with reasoning on, but 7.7 s median and up to 28 s, too slow for a 3–6 s budget.
- **Weak spots:** self-introductions asked back instead of ignored, questions about the conversation, follow-ups taken for small talk, complete document questions asked back.
- **Our conclusion:** a stronger model, or a strong agent at the start, would solve the input flow: reasoning alone took the same 4B model from 73 to 86. On this GPU it is too slow, so the fixes are in code and prompts for now.

## 7. Still open

- Finish the input flow: fixes for follow-ups taken for small talk, and for complete document questions that are asked back.
- The similar-question search before the SQL agent and the document agent: built, not tested with the current flow.
- The SQL agent's broad-question test.
- A rerun of the document test after the input fixes.
