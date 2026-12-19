# Operations Assistant — PoC

Design choices for the capstone, recorded as they are decided.

## 1. System Context (C1)

System name: **Operations Assistant**. In C1, the system is one box holding all services, the database and the documents. The actors (Admin, Employee, Customer) and the external **LLM Providers** system (self-hosted Qwen + OpenRouter API) sit around it.

### 1.1 Users (actors)

| Actor | Can access | Can upload documents |
|---|---|---|
| **Admin** | Everything: all orders and all documents. Can do anything (upload, replace, delete documents, …) | Yes. Mainly responsible for uploading documents for ingestion |
| **Employee** | Everything: all orders and all documents | No |
| **Customer** | **Their own** orders and order-related documents only (e.g. Stripe Shop Terms) | No |

**Assumption:** document upload is manual, done by the Admin through an upload section in the application. Automated ingestion is not needed at the current company scale.

### 1.2 Authentication

- Username + password login, through a minor frontend and backend.
- Accounts:
  - `admin`
  - `employee`
  - one account per Northwind customer: 93 accounts, the username is the `CustomerID` (e.g. `ALFKI`)
- The password for every account is `password`, **stored hashed** with **Argon2**.
- Login returns a **JWT** with the user's role and `customer_id`, stored in an **httpOnly cookie**.

### 1.3 Channel

All three actors use the same backend.

- **Frontend:** React + TypeScript.
- **Backend:** FastAPI, async.
- **Streaming:** responses will be streamed, added at the end.

### 1.4 Security principles

- **Data scoping is enforced at login, not left to the LLM.** A customer's identity comes from the token, never from the prompt, and every data access is limited to that customer.
- **Guardrails on every step:** query, retrieval and output.
- **A dedicated model detects SQL injection** in user input.

### 1.5 Data sources

- **Northwind database** (customers, orders, products, shippers, …): internal to the system.
- **Policy documents** (PDF): see [src/data/sources.csv](src/data/sources.csv) for origin and licenses.
  - OpenGov HR Manual: leave, expenses, travel, conduct
  - GitLab Acceptable Use Policy
  - GitLab Data Classification Standard
  - Stripe Shop Terms of Use: returns, refunds, shipping

### 1.6 LLM providers

1. **Primary: self-hosted Qwen**, running on our own instances in a cloud environment (e.g. Google Cloud).
2. **Fallback: OpenRouter API** (cloud), using a Gemini model, when Qwen fails or is unavailable.

### 1.7 Deployment

- **PoC:** everything runs on the laptop, or is called through an API.
- **Production:** models need GPUs. The options are:
  - our own servers that scale with demand
  - self-hosting on cloud instances
  - purely using APIs
- GPUs are not rented permanently. The self-hosted model runs on instances that scale up and down with demand.

## 2. Architecture style

- **Modular by default.** The application is built as separate modules, so that moving a module from the monolith to its own microservice is easy later.
- **Models are microservices.** Every model runs as its own service, because:
  - its demand and scaling differ from the rest of the app (GPU)
  - its health must be checked independently
- The model services are:
  - **LLM (Qwen):** heaviest
  - **Cross-encoder reranker** (GPU): medium weight, heavier than the embedding model, so it needs its own scaling under many concurrent questions
  - **Embedding model:** lightest, on the CPU
  - **Guard models:** PIGuard (prompt injection) and SQLQueryShield (malicious SQL), on the CPU
  - **Decision model:** OpenDecider-nano, routes each message to documents, orders or other, on the GPU
- **Each microservice exposes an API, including a health check.** The caller checks a model service's health before calling it.
- **Two gateways, each its own service.** They check the health of their providers and fail over, always local first. If no provider can answer, they return a clear error.
  - **LLM Gateway:** `POST /v1/chat/completions`: Qwen, then Gemini on OpenRouter
  - **Decision Gateway:** `POST /v1/decisions`: OpenDecider-nano, then Jev on OpenRouter (same request and response shape)
  - When a fallback is used, that message leaves the machine; the `X-LLM-Provider` header says who answered.
- **GPU pool, one service per model.** In the cloud, the GPU models share one pool of GPUs that grows and shrinks with demand, but each stays its own service with its own scaling and cost.
  - On the PoC laptop (6 GB), Qwen, the decision model and the cross-encoder share one GPU: 5.8 GB in use. The embedding model and the guards don't fit next to them, so they run on the CPU.
  - Each service's device is a setting: `RERANKER_DEVICE`, `DECISION_DEVICE`, `EMBEDDING_DEVICE`, `GUARD_DEVICE` (`cuda` or `cpu`).
  - If other programs need GPU memory, Windows can move part of Qwen to normal memory, and answers become about 6 times slower. Restarting `qwen-svc` fixes it.
- **Guard Service: no gateway either.** There is no fallback: if it is down, messages and SQL are not let through.
  - Its scores are an extra layer. Read-only access is guaranteed by query validation, database grants and row-level security.
  - Text longer than a model's window is checked in overlapping windows, and the highest score counts.
  - Model revisions are pinned, and no code from the model repos is executed.
  - Licences: PIGuard is MIT. SQLQueryShield's model page states no licence; it is downloaded from Hugging Face for this PoC and not redistributed here. Check it before any commercial use.
- **Embedding and reranker: separate microservices**, even though they are light:
  - the embedding service is shared by ingestion and query, so one model version is used for both
  - the reranker needs its own scaling under many concurrent questions
  - keeping them out of the app means app replicas don't each load model weights
- **Embedding and reranker services: no gateway.** They have no alternative provider, so there's nothing to route to. The caller checks their health directly.

## 3. Simulated "today"

Northwind's newest order is from 28 Oct 2023. For date-based policy checks (e.g. the 30-day return window), the PoC treats the newest order date in the database as "today". The value can be overridden in configuration. The data itself is not changed.

## 4. Ingestion

Admins upload policy PDFs; the **Ingestion Service** turns them into searchable chunks. Only admins can reach it: the Backend checks the JWT role (403 otherwise) and forwards to the service, which listens on localhost only.

### 4.1 Flow

1. **Health gate.** Before any work (preview or ingest), the service checks PostgreSQL, the Embedding Service, the LLM Gateway, the vector DB and object storage (write probe). If any fails, it stops with a 503 naming the failed dependency. `GET /health` reports each one.
2. **Upload → preview.** The PDF is validated (`.pdf`, `%PDF-` header, readable, not encrypted, ≤ 25 MB), staged in object storage, parsed, and Qwen (through the LLM Gateway) writes a 2–4 sentence **description** from a **document map**: title + file name + the full heading tree + the first ~500 tokens of text. Qwen never sees the whole PDF. The admin also picks the **audience**: `staff` (admin + employee, the default) or `all` (customers too).
3. **Review → Next.** The admin can edit the description, then presses **Next**. A background job runs: chunk → `chunks.json` to storage → embed the chunks → BM25 keyword vectors for every level → vectors to the vector DB. Status: `pending → processing → done | failed`.

**Progress in the admin panel:**

| Phase | Steps shown | Source |
|---|---|---|
| Upload | uploaded bytes, as a percentage | XMLHttpRequest upload events |
| Preview | Validating, Checking services, Storing the upload, Parsing PDF layout, Normalizing text, Writing the description (LLM) | the browser picks the `upload_id` and polls it |
| Ingestion job | chunking → embedding n/total → keyword vectors → storing vectors → verifying → done, with a percentage | stored on the version row |

A re-uploaded document is listed again as soon as its new version starts.

### 4.2 Versioning

- `document_id` is stable per logical document (the file name, slugified); `version` increments; `content_hash` is the file's SHA-256.
- Same hash as the live version → skipped with a message.
- **Force re-ingest** makes a new version even if the file is unchanged, for when the pipeline itself changed: the checkbox in the admin panel, `force=true` in the API, or `scripts/seed_documents.py --force`.
- Changed file → new version. When it is done it goes live; the old version is marked `superseded` and its vectors are removed. Its files stay in storage.
- A failed job leaves the previous version live.
- Delete removes the document's vectors and marks it `deleted`; files are kept.
- Registry: tables `documents` and `document_versions` in PostgreSQL (`scripts/setup_documents_db.py`, additive).

### 4.3 Storage split

- **Object storage** (local folder `poc/storage/`, behind a put/get/exists/delete interface, so it can be swapped for S3/MinIO): `documents/{document_id}/v{n}/original.pdf`, `parsed.json` and `chunks.json`. `chunks.json` holds the section tree (parent nodes with their child ids and full text) and every chunk's text, heading path, pages, position and hash.
- **Vector DB** holds only vectors + IDs + filter metadata: the node's id, `document_id`, `version`, `audience`, `node_type`. No text. A match is resolved by its id in storage.
- **Vector DB choice: Qdrant**, the real server (Windows binary from Qdrant's GitHub releases) as its own process on port 6333, cosine distance, 768 dims. Two collections: `doc_chunks` (one point per searchable node, see 4.7) and `doc_descriptions` (one point per document version, for routing questions to documents).

### 4.4 Parsing

The parser is dynamic per document; nothing is hard-coded per file.

- **Docling** does the layout: paragraphs, lists, tables (as rows) and reading order. OCR is off; the PDFs are text PDFs.
- **PyMuPDF** adds font sizes and weights, hyperlink areas and bookmarks.
- **Heading levels** come from the first signal that works. The one used is recorded as `heading_source`.
  1. **PDF bookmarks.** A single top-level bookmark is the document title.
  2. **Font statistics.** Body size is the size covering the most characters. Headings are short standalone lines larger than body, or bold at body size. Distinct sizes, ranked largest first, become L1, L2, … The largest size, used once on page 1, is the title.
  3. **Numbering** (`7.`, `7.2`) adds depth within a size.
  - Current PDFs: the HR manual uses bookmarks; AUP, Data Classification and Stripe use fonts.
- **Tagged-PDF heading tags (H1–H6) exist as an optional first signal, but they are OFF** (`USE_STRUCT_TAGS=false`, in `parsing/struct_tags.py`).
  - On the sample documents, the authors' tags gave worse parents: in AUP a "Note" H2 swallowed 12 sections, and in Data Classification YELLOW/GREEN sat under "Personal Data and Team Member Safety".
  - When it is off, none of that code runs.
- **Content-first: only the document's structure is kept.** That means the title, sections, subsections, paragraphs, lists and tables.
  - An element is kept or dropped for **what it is**, using Docling's layout label: `title`, `section_header`, `text`/`paragraph`, `list_item`, `table`, and `caption` only when attached to a table.
  - Everything else is dropped by label and counted in the parse stats: `page_header`, `page_footer` (page numbers, running heads, print stamps), `picture`, `document_index`, footnotes, …
  - **Nothing is cropped by page geometry.** We don't know a document's layout, so there is no top/bottom margin rule.
- **Noise removed:**
  - **Link-only navigation, only outside the content.** This covers two places:
    - link-only items before the title (site banner, breadcrumbs, page labels);
    - the trailing site footer: a run of 5+ link-only items at the very end, with no real heading after it.
  - A link list that a heading or a "…:" lead-in introduces, or one that is a single list, belongs to its section. Inside a section, link lists (References, examples) are content and are kept as plain-text links.
  - **Icon-font UI chrome**, such as "View page source - Edit this page".
  - **Taxonomy links:** a "Tags:" / "Categories:" label followed only by link items. A label followed by real text is kept.
  - **Version stamps.** Lines like "Last updated: …" and "Last modified …: commit message" are taken out of the text and kept in the document's `version_info`.
- **Hyperlinks become plain-text links.** The visible text is kept and the URL follows in parentheses, e.g. `Privacy Policy (https://stripe.com/privacy/media-policy)`.
  - Tracking parameters (`utm_*`, `fbclid`, `gclid`, …) are removed.
  - Same-page anchors keep only their text.
  - If the visible text already is the URL, it is written once.
  - A link that wraps onto the next line is joined first.
- **Unreadable characters are repaired.** A character Docling outputs as `U+FFFD` is recovered from the PDF's own text layer, by matching the text on either side of it.
- Text split across page breaks is re-joined, and empty sections are dropped.
- Check the result with `uv run python scripts/inspect_parse.py [--blocks]`.

### 4.5 Normalization

This is its own step (`ingestion/normalize.py`), run between parsing and chunking on every heading and block:

- Unicode NFKC, which also turns ligatures like "ﬁ" into "fi"
- curly quotes become straight quotes; dash variants become `-`
- non-breaking spaces become normal spaces
- zero-width characters, BOM and soft hyphens are removed
- words hyphenated across a line break are re-joined
- any `U+FFFD` still left is removed
- whitespace is collapsed and table cells are compacted (`| a | b |`)

`scripts/verify_ingestion.py` re-scans every stored chunk for leftovers:

- replacement characters
- invisible characters, ligatures and curly quotes
- double spaces and padded table cells
- version-stamp lines
- icon glyphs
- navigation-like runs of lines

It also runs a **coverage check**. Every text line of the original PDF is looked up in what was stored: chunk texts, heading paths, the title and `version_info`.

- Both sides are compared as NFKC, lowercase, letters and digits only. The added `(https://…)` links are ignored.
- Every line not found is printed with its page, so a person can judge each one as noise or lost content.
- Short lines can match by chance elsewhere in the text, so the check proves loss, not keep.
- Current result:

  | Document | Lines not found | What they are |
  |---|---|---|
  | AUP | 4 | "The GitLab Handbook" page label, the "Tags:" line and its tag links, "View page source - Edit this page" |
  | Data Classification | 5 | same as AUP (one more tag link) |
  | HR manual | 2 | the page numbers "3" and "7" |
  | Stripe | 126 | the stripe.com site menu and footer on pp. 8–11 |

### 4.6 Chunking

- The tree is Document → L1 → … → Ln → content. A **child** is text from one section only.
- A section that fits stays **one child**, untouched.
- Larger sections are split with LangChain's `RecursiveCharacterTextSplitter`, in this separator order: paragraph → line → sentence → `;` → `,` → space.
- Sizes are measured in **BGE tokens**: max **350**, overlap ~**40** (about one sentence).
- A list stays with its lead-in sentence. A table stays whole, or is split by rows with the header repeated.
- The **embedded text** is `Title > L1 > … > Ln` + the child text, always ≤ 512 tokens. The child budget shrinks when the heading path is long.
- **Parent** section nodes are stored with their child ids and full text, but not embedded.

### 4.7 What is searchable

Dense search covers the chunks; keyword search covers every level, so words in a heading or spread over a whole section can match the section itself.

| `node_type` | Text indexed | Dense (BGE) | Keyword (BM25) |
|---|---|---|---|
| `chunk` | heading path + chunk | yes | yes |
| `section` | heading path + everything under it, subsections included | no | yes |
| `document` | title only | no | yes |

- BM25 runs in-process with `fastembed` (`Qdrant/bm25`: stemming + stop words); Qdrant applies IDF at query time. It has no 512-token limit, so long sections are indexed whole.
- A node's own heading counts 3 times (`BM25_HEADING_WEIGHT`). Across all four documents, this put the right section first for 93 of 102 section titles, against 83 without it.
- A section that is a single unsplit chunk has the same text as that chunk, so it isn't added twice.
- The document node holds only the title: a whole document is never returned as one match.

### 4.8 Chat over the documents

The **Chat Service** (LangGraph, `src/chat/`) runs these steps. The Backend forwards each message with the role from the verified login token.

1. **Guard**: PIGuard checks the message for prompt injection. If the guard is down, nothing passes.
2. **Router**: the decision model picks `documents`, `orders` or `other`. `orders` answers "not available yet"; `other` gets a polite refusal. If the decision model is less than 66% sure, the LLM picks the route instead; if the LLM is down, the decision model's choice stands. On 33 questions not used while building it, this raised correct routes from 25 to 31.
3. **Search**: dense and BM25 in parallel (20 each), filtered by the user's audience inside the vector DB, fused with RRF.
4. **Rerank**: the cross-encoder scores the best 10. Between a section and a chunk inside it, the higher score wins. A winning chunk also brings its previous and next siblings. At most 4 sources and 3,000 tokens go to the LLM; sections over 1,500 tokens compete only through their parts.
5. **Answer**: the LLM answers from the sources only, citing them as `[1]`. Citations of sources that don't exist are removed. If the sources don't hold the answer, the user is told so.

The answer is **streamed** to the page while it is written (LLM Gateway → Chat Service → Backend → browser), with the first words after about 0.5–1 s. At the end, the checked answer and its sources replace the streamed text. Each source is a hint that expands to the passage it came from. A provider can only be replaced by its fallback before the first word is out.

`scripts/test_chat.py` measures this on 22 questions with known answers, 4 that no document answers, and 3 where a customer asks about staff documents:

| Measure | Result |
|---|---|
| Passage with the answer among the sources | 22/22 (first: 20) |
| Right facts in the reply | 21/22 (1 blocked by the guard) |
| Unanswerable questions refused | 4/4 |
| Staff documents hidden from customers | 3/3 |
| Median time | guard 120 ms, route 78 ms, retrieval 139 ms, answer 630 ms |

Not built yet: follow-up questions (memory), query rewriting for questions with several parts.

### 4.9 Running it

| Service | Command (from `poc/`) | Port |
|---|---|---|
| Vector DB (Qdrant) | `uv run vectordb-svc` | 6333 |
| Embedding Service | `uv run embedding-svc` | 8001 |
| Qwen (llama-server) | `uv run qwen-svc` | 8080 |
| LLM Gateway | `uv run gateway-svc` | 8003 |
| Reranker Service | `uv run reranker-svc` | 8002 |
| Guard Service | `uv run guard-svc` | 8006 |
| Decision Service | `uv run decision-svc` | 8007 |
| Decision Gateway | `uv run decision-gateway-svc` | 8009 |
| Chat Service | `uv run chat-svc` | 8005 |
| Ingestion Service | `uv run ingestion-svc` | 8004 |
| Backend | `uv run poc` | 8000 |

`uv run python scripts/test_guard_and_router.py` measures the guards and the router on labelled examples (`--compare-fallback` also asks Jev on OpenRouter).

One-time setup:

- `uv run python scripts/setup_documents_db.py`: creates the registry tables.
- `uv run python scripts/seed_documents.py`: ingests the four PDFs through the same API. Stripe Shop Terms → `all`; the others → `staff`.
- `uv run python scripts/verify_ingestion.py`: checks the result. Embedded texts fit in 512 tokens, every searchable node is stored with the right vectors, every `chunk_id` resolves in storage, each section is found by its own title in the keyword top 10, and the text re-scan finds nothing. Then it lists the PDF lines the coverage check didn't find (`--no-coverage` skips this).
