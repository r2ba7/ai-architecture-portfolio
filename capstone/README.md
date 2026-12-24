# Musa3id: design record

What was designed, built and measured, and why. The [architecture document](architecture-document.md) is the summary, with [supplementary materials](supplementary-materials.md); the details of each part are in [poc/README.md](../poc/README.md); all scores are in [metrics.md](metrics.md).

Domain: **Operations Assistant**: policy Q&A over company documents, plus read-only order lookups in the Northwind database. Three actors: Admin, Employee, Customer.

## Status

| Part | Status |
|---|---|
| Data sources, ingestion, model services, gateway | Done |
| Input agent, document agent, SQL agent, combiner | Done |
| Memory, feedback, logs, monitoring, versions | Done |
| Three judges (SQL, documents, user) | Work; started by hand, no schedule yet |
| Diagrams C1, C2, C3 | Done |
| Architecture document | Written, with the values of the final runs |
| Final test runs | Done: 100 questions per component, 40 messages for the whole system |
| Slides, PDF of the document | Done |
| Demo video | Done: [Google Drive](https://drive.google.com/drive/folders/15kXTCv6z2HyjtaqF1W9R6Gotgml2VVUA?usp=sharing) |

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
| Guard | Horizon-Labs prompt-injection-guard-small (8-bit ONNX) | CPU | prompt injection in messages |
| Decision (off) | OpenDecider-nano | GPU | was the router; Qwen was better (259/271 against 232) |

The guard's model revision is pinned; those of the embedding model and reranker are not yet. Swapping a model is a setting (`*_MODEL_ID`).

## 3. Gateways and fallbacks

- **LLM Gateway** (`POST /v1/chat/completions`): Qwen first, **Gemini (gemini-3.1-flash-lite) on OpenRouter** as the fallback. It checks every provider's health every few seconds, and a failed call to Qwen fails over at once. The `X-LLM-Provider` header says who answered; any call to OpenRouter raises an alert in Grafana.
- **Decision Gateway** (`POST /v1/decisions`): OpenDecider-nano, then Jev on OpenRouter. Off: not used now.
- **No gateway** for the embedding, reranker and guard services: they have no other provider. The caller checks their health. If the guard is down, nothing passes.
- **Lost GPU:** the gateway notices when Qwen's graphics card is lost and marks Qwen unhealthy ("start Qwen again"). The reranker then answers 503 until it is restarted.
- The judges ask Qwen directly, never the fallback, so no saved conversation leaves the computer.

## 4. Offline ingestion (batch)

Admins upload PDFs; the Ingestion Service makes them searchable. Details: poc/README.md, section 4.

1. **Health gate:** database, embedding service, LLM Gateway, vector DB and storage must all answer, or nothing starts.
2. **Upload → preview:** the PDF is checked, stored and parsed, and Qwen writes a 2–4 sentence description from a map of the document (title, heading tree, first ~500 tokens). The admin edits it and picks the audience: `staff` or `all`.
3. **Parse:** Docling for layout, PyMuPDF for fonts and bookmarks. Heading levels come from bookmarks, else font sizes, else numbering. Only the structure is kept; navigation, page headers and footers, icons and tag links are dropped. Links become plain-text links.
4. **Normalize:** NFKC, quotes, dashes, invisible characters, hyphenation, whitespace.
5. **Chunk:** a section that fits stays one chunk; larger ones are split recursively (paragraph → line → sentence → clause → word), at most 350 BGE tokens with ~40 overlap. Each chunk is embedded with its heading path, within 512 tokens.
6. **Index:** dense vectors for chunks; BM25 for every level (chunk, section, document title), with a node's own heading counted 3 times. Qdrant holds vectors and ids only, never text: document text is in object storage, conversation summaries and answered questions are in PostgreSQL.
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

### Results (152 messages in 25 realistic conversations, `evals/scripts/test_document_chats.py`)

| Version | Right | Median time | Notes |
|---|---|---|---|
| Old workflow (verify sources, rewrite, correction round) | 142 | 11.2 s | 5.3 LLM calls per message: too heavy for the shared GPU |
| Score threshold 0.005, rewrite with votes | 127 | 7.2 s | |
| Threshold, rewrite fused by RRF, top 3 | 124 | 8.3 s | |
| **Top 5 by rank, writer's "not found" retried once with a rewrite** | **134** | 10.1 s | all 22 questions without an answer refused |
| Final design: the same without the rewrite | about 131 (not run: the 3 answers the rewrite added drop out) | lower | |

These runs used the input flow of that time. Most misses came from there, not from the search. The final run (2026-12-23) asked the document agent 100 questions directly: 90 right, P95 12.6 s.

### How to refine it later (built, switched off)

1. **Top K above a threshold instead of always top K** (`SCORE_THRESHOLD=true`): fewer sources for the writer, so faster and fewer tokens. It needs a threshold set for this reranker on more questions; 0.0005–0.001 kept 93–95% of the right chunks.
2. **Rewrite the question when nothing is found** (`REWRITE=true`): the LLM writes the question in 4 other ways, each is searched, the results are fused by RRF and the top 5 go to the writer once more.
3. **Swap the cross-encoder** only if the ranking itself gets worse on new questions: today the ranking is good, and only its scores are badly scaled.

## 6. Input agent (final design)

Guard → input agent → each part goes to its place → one reply.

1. **Guard:** a small classifier checks the message for attacks. If it is down, nothing passes.
2. **Input agent** (at most 5 LLM calls, usually 1 or 2): it knows the latest 3 turns, the facts about the user, an open question if there is one, and the names in the message that are in the database. Every part of the message gets exactly one tool:

| Tool | For |
|---|---|
| `send_to_database` | a value, list, date or count from the records |
| `send_to_documents` | a rule or policy |
| `reply` | small talk, or a question about the user or earlier conversations |
| `ask_user` | a question that misses what it depends on |
| `discard` | insults, changes to data, off-topic requests; with a short reply |
| `fetch_memories` | older turns and earlier conversations, when needed |

3. **Code checks:** no meaningful word is left without a tool, one tool per part, and no own reply to a question that names a product, supplier or shipper.
4. **If it handles nothing,** the router places the whole message.

**Measured:** 82 of 100 in the final run, P95 7.5 s.

## 7. SQL agent (final design)

Customer check → plan → write queries → check → run → write the answer → check the numbers.

- **Small steps, small contexts:** the plan sees only table names and links. The writer of the queries sees only the columns of the planned tables. The writer of the answer sees only the question and the results.
- **Safety:** an allowlist, a role that can only read, and row-level security. There is no guard model for SQL: the one we tried blocked 118 of 345 correct queries.
- **Mistakes that don't raise an error** are caught in code: totals inflated by a join, revenue without the discount, a filter nobody asked for.
- **Charts** are chosen by code from the shape of the result.

**Measured during development:** 71 of 75, 37 of 40 on the second set, and 21 of 27 on broad questions. **Final run (2026-12-23):** 84 of 100: 69 of 80 normal and 15 of 20 broad questions, P95 15.8 s.

## 8. Combiner

Only used when a message has several answers. Qwen writes them as one reply; code then compares numbers and sources, and shows the answers under separate headings if anything was lost or added. On 50 cases Qwen got 44 right and Gemini 50. In the final run Qwen got 87 of 100. We still use Qwen, so that the answers don't leave the computer; Gemini is only the fallback.

## 9. Still open

The to-do list is in the [supplementary materials](supplementary-materials.md#s1-use-cases-and-to-do-list). The latency budgets and release gates are proposals, set from the final runs.
