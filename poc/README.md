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
  - **Guard model:** Horizon-Labs prompt-injection-guard-small, 8-bit ONNX (prompt injection), on the CPU. Generated SQL has no model check (see the SQL agent)
  - **Decision model:** OpenDecider-nano, checks whether a customer asks about other customers' data, on the GPU
- **Each microservice exposes an API, including a health check.** The caller checks a model service's health before calling it.
- **Two gateways, each its own service.** They check the health of their providers and fail over, always local first. If no provider can answer, they return a clear error.
  - **LLM Gateway:** `POST /v1/chat/completions`: Qwen, then Gemini on OpenRouter
  - **Decision Gateway:** `POST /v1/decisions`: OpenDecider-nano, then Jev on OpenRouter (same request and response shape)
  - When a fallback is used, that message leaves the machine; the `X-LLM-Provider` header says who answered.
  - A request with the header `X-LLM-Provider: openrouter` goes to OpenRouter only. The combine step does this, so its answers always leave the machine.
- **GPU pool, one service per model.** In the cloud, the GPU models share one pool of GPUs that grows and shrinks with demand, but each stays its own service with its own scaling and cost.
  - On the PoC laptop (6 GB), Qwen, the decision model and the cross-encoder share one GPU: 5.8 GB in use. The embedding model and the guards don't fit next to them, so they run on the CPU.
  - Each service's device is a setting: `RERANKER_DEVICE`, `DECISION_DEVICE`, `EMBEDDING_DEVICE`, `GUARD_DEVICE` (`cuda` or `cpu`).
  - If other programs need GPU memory, Windows can move part of Qwen to normal memory, and answers become about 6 times slower. Restarting `qwen-svc` fixes it.
- **Guard Service: no gateway either.** There is no fallback: if it is down, messages and SQL are not let through.
  - Its scores are an extra layer. Read-only access is guaranteed by query validation, database grants and row-level security.
  - Text longer than a model's window is checked in overlapping windows, and the highest score counts.
  - Model revisions are pinned, and no code from the model repos is executed.
  - Licences: Horizon-Labs prompt-injection-guard-small is Apache-2.0.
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

### 4.8 Chat

The **Chat Service** (LangGraph, `src/chat/`) runs these steps. The Backend forwards each message with the role from the verified login token and the memory (4.10).

```
guard -> understand -> choose places -> answer each part -> (more than one part?) combine -> user
         rewrite,       documents,      SQL agent (4.9), document agent,
         split          orders, memory  or an answer from memory
```

1. **Guard**: the input guard checks the message for prompt injection. If the guard is down, nothing passes.
2. **Understand** (`INPUT_FLOW`): one structured LLM call (`one_step`) rewrites the message with the memory ("and when was the last one?" becomes "When was my last order?"), splits it into questions and marks each complete or incomplete; an incomplete one is asked back, with what is missing. Before it, a **code handshake** fills a short reply to a question we asked ("Chai", "order 10248") into the open request, without an LLM call. `INPUT_FLOW=agent` runs an input agent with tools instead, kept for comparison. Only this step and answers from memory see the conversation; the agents get a complete question. "I", "me" and "my" always mean the signed-in user, from the login token. Not finished: see [capstone/README.md](../capstone/README.md), section 6.
3. **Choose places**: the router picks `documents`, `orders`, `conversation` or `other` for each question (see below). Questions about the conversation are answered from memory. A self-introduction ("Hi, I'm Maria Anders") goes to `other`: it is stored, but left out of the memory. Company data is always looked up again: "check my orders" never gets an earlier answer, which may be old.
4. **Answer**: all database topics go to the SQL agent as one question, because it plans its own queries. Every document topic is a run of the document agent (below). Parts run one after the other: they share one GPU.
5. **Combine**: only if there is more than one part. Code numbers the sources throughout, and Gemini on OpenRouter writes the answers as one text (the gateway sends this step there only, `COMBINE_PROVIDER`). Code then compares: if a number or source is missing or new, or Gemini doesn't answer, the user gets each answer under its own heading instead. Long answers always stay under headings. Gemini, not Qwen: on 50 cases of `scripts/test_combine.py` Qwen got 44 right (5 times it copied "no answer" without saying for which question), Gemini 50; Gemini on all 106: 106 right, median 1.1 s.

`scripts/test_memory.py` measures steps 1 to 3 on 57 messages: 54 right, median 1.8 s, max 5.7 s.

#### Router

Qwen reads a short overview of what the documents and the sales database contain and answers with one letter, one per place (documents, orders, the conversation, other). That is a single step for the model, and the probability of each letter says how sure it is. Compared on 271 labelled questions (254 in `evals/router.jsonl`, the rest in other files of `evals/`):

| Router | Right | Time per question |
|---|---|---|
| **Qwen, one letter (GPU): used** | **259** | **0.12 s** |
| Qwen, answer as JSON (GPU) | 256 | 0.49 s |
| OpenDecider-nano (GPU) | 232 | 0.06 s |
| OpenDecider-nano (GPU), and Qwen as JSON when it is less than 66% sure: used before | 252 | 0.06 s, or 0.55 s with Qwen |
| OpenDecider-nano (CPU) | 232 | 0.36 s |
| decider-2b, 4-bit (CPU) | 235 | 1.09 s |
| opendecider-small, 4-bit (CPU) | 209 | 1.24 s |

Each model has the better of two texts, a short one and the full overview; opendecider-small was only tested with the short one. The questions were written for this project, so expect a little less on real ones.

**Names:** a model can't know our customers and products, so code looks up the names in the question (customers, contact persons, suppliers, shippers, products) and tells the router what they are. For a customer only products and shippers are looked up, so that the answer can't show who our other customers are.

| Questions | Without names | With names: used |
|---|---|---|
| The 254 in `evals/router.jsonl` | 249 | **250** |
| 110 new ones, `router_new.jsonl` | 99 | **102** |
| 100 with names, `router_names.jsonl` | 87 | **96** |

**Decision:** Qwen is the router for now: the most right answers, and no extra model. Its weak point is that it shares one GPU with all other Qwen calls, so under load a question waits for its route. A router should be fast, so the plan is a small model trained on our own questions (see "To improve later" in 4.10).

#### Questions like an earlier one

While the router decides, the Chat Service also looks for a similar question that was answered before, by any user (Qdrant collection `answered_questions`). What is reused is the way to the answer, never the answer itself: the checked SQL goes to the SQL agent as an example to adjust, and the document sections are read again. So the result is always fresh, and the rights of the user who asks now decide what they see.

- **Matching:** the embeddings pick the 5 closest questions and the cross-encoder confirms the best one (score 0.9 or higher). Embeddings alone can't tell a similar question from one that only looks like it.
- **What is stored:** only questions whose answer passed its checks. A thumbs down takes it out again.
- **Masking:** names of customers, people, suppliers, products and places, and codes, years and numbers are replaced before saving, in the question and in its SQL: "How many orders did [customer] place in [year]?". If the list of names can't be loaded, nothing is stored.
- **Who can use it:** questions asked by customers help everyone; questions asked by staff help staff only.

`scripts/test_similar.py` measures it: 29 of 40 similar questions matched, none of the 5 look-alikes did, and 10 repeated questions took a median of 8.1 s instead of 9.7 s. A long analysis took 54 s instead of 109 s.

#### Document agent

The order of the agent's steps is fixed in code; the LLM fills in each step as JSON. 2 LLM calls per question.

```
search -> top 5 by rank -> write answer -> verify answer -> user
                                |
                                +-- the sources don't answer it --> "not in the documents"
```

- **Search**: dense and BM25 in parallel (20 each), filtered by the user's audience inside the vector DB, fused with RRF. The cross-encoder orders the best 10, and the **top 5 by rank** are the sources, without a minimum score. Between a section and a chunk inside it, the better one wins. A winning chunk brings its neighbours, each only if the cross-encoder scores it against the winning chunk at 0.005 or more.
- **Write answer** (reasoning off): the writer judges the sources itself (`found`) and writes quotes, calculations (such as weeks to days) and the answer. If the sources don't answer it, the reply is the fixed "not in the documents" text. Code keeps a citation only if its quote is really in that source, and checks that every number comes from the sources, the question or a calculation.
- **Verify answer** (reasoning off): true or false, does the answer fit the question and the sources? If not, or if code found an unknown number, the answer is still shown, with "Note: an automatic check could not confirm this answer."

Switched off, as refinements: `SCORE_THRESHOLD=true` takes only passages above `PASSAGE_MIN_SCORE`; `REWRITE=true` searches once more in 4 versions of the question (fused by RRF, top 5) when the writer finds no answer.

The page shows each step in a progress bar, and each source expands to its passage.

`scripts/test_document_chats.py` runs 152 messages in 25 realistic conversations; `scripts/test_document_rules.py` checks the rules without models (463 checks). Results and the reasons for this design: [capstone/README.md](../capstone/README.md), section 5. In short: the reranker ranks the right chunk first for 90% of answerable questions and in the top 5 for 96%, but its scores are too small to cut at; with the top 5 by rank and a rewrite on, 134 of 152 were right and all 22 questions without an answer were refused.

### 4.9 SQL agent

The **SQL Agent Service** (LangGraph, `src/sql_agent/`) answers questions from the Northwind database. It is a workflow with one agentic step: code runs the steps around it in a fixed order, and only the query loop lets the LLM choose its next tool.

1. **Names** (code): which names in the question are in the database, and what they are ("Chai is a product, products.product_id = 1"). The plan and the agent get them with their ids.
2. **Customer check** (customers only): does the question need other customers' data, or figures of the whole company? A separate LLM call answers before anything is planned. If so, it is refused.
3. **Plan**: sees the names and purpose of every table and how the tables link (their foreign keys), but no columns, so it holds for 100 tables too. It always gives at least one lookup, at most 5. Each lookup says what it finds, the tables it reads in link order, and its measure (what is counted or added up, over which table's rows), in the user's words and never as columns. A request to change, cancel, create or delete something is flagged (`change_request`) and refused by code; the agent doesn't run.
4. **Schema** (code): purpose, columns, types and keys of the planned tables. The agent starts with a fresh context that holds only these. A query on a table whose columns it hasn't seen is not run. `need_table` gets another table, once.
5. **Query** (the agent): one query per lookup, all in one reply. It reads errors and repairs only the failed query, at most twice, with reasoning on for the repair only. If no column holds what is asked, it says so (`cannot_answer`) instead of answering with another column. Code decides that querying is done: every lookup has a result, and no result has a note for the agent (such as "join the name").
6. **Write**: a separate LLM call with a fresh context: the question and the latest result of each query, nothing else. It writes the sentences; code adds every result of several rows as a list with all its rows and their number. Code checks every number and date against the results; a made-up one goes back to the writer once, and what is still not confirmed is left out.
7. **Join**: code puts the answers of the parts together.

- **Who sees what:** staff see every customer's data in 13 tables; a customer sees only their own rows in 6 tables. The identity comes from the login token, never from the message. A customer's agent is told their customer code and the other tables from the start.
- **Read-only, in three layers:** a parsed allowlist (one SELECT, known tables, columns and functions), a database role that can only read, and row-level security with an identity the role can't change. These block what is dangerous and nothing else. The SQL guard model (SQLQueryShield) was removed on 2026-12-23: it blocked a third of correct queries and missed `OR 1=1` and `UNION ... password_hash`, which the database alone refuses or keeps inside the user's rows.
- **No invented numbers:** numbers and dates in an answer must come from a query result.
- **Silent mistakes are caught in code:** counts and sums inflated by a join (also inside a subquery), revenue without the discount, date limits that cut off the last day, filters and periods nobody asked for, misspelled names, and a number where a name belongs ("shipper 1").
- **Staff see all the work** as an expandable hint: every query with its result or error, and whether the code checks confirmed the answer. Customers don't.
- **Column descriptions:** every table and column has a short description and an example value in the database, and the agent gets them with the schema ("There is no amount column: sales = unit_price * quantity * (1 - discount)"). Values for private columns are made up.
- **Long lists:** a result returns at most 100 rows, and code adds the real total with a COUNT query. "Show all my orders" gives the total and the newest 10. A result of more than 100 rows for a question that asks for no list is a failed query, to be added up instead.
- **Charts (`plot_data`):** code decides from a result's shape, without an LLM, whether it gets a chart: a time column with 1 to 3 number columns is a line (revenue per year), one name column with numbers and 2 to 20 rows is a bar (top 5 customers), anything else gets none. The chart holds the result's own numbers; every answered part returns its charts in `plots`. The frontend doesn't draw them yet.
- **Time is limited:** a simple question has 20 s and 6 LLM calls, a broad one (2 or more lookups) 40 s and 8. Then the user gets the results so far and what is missing.
- **"Last year" and "this year"** are given to the plan and the agent as plain years, from the simulated today.
- One question runs at a time, because Qwen's context is shared.

`scripts/test_sql_agent.py` tests the guardrails (219 checks), the database role (57), the mistake checks (56), the flow with a scripted LLM (152) and the charts (16), and real questions on Qwen: `live` (75) and `broad` (110 overviews, analyses and comparisons with 297 required facts). `holdout` (40) and `holdout_broad` (27) were written outside this project and run only when named. Facts are counted strictly next to the score. `scripts/test_scope.py` measures the customer check on 144 questions, each asked twice:

| Who decides | Right | Time |
|---|---|---|
| **A separate LLM call before the plan: used** | **276/288 (96%)** | median 0.94 s |
| The planner, in the same call as the plan | 235/288 (82%) | no extra call |

On the 34 questions that were written after its wording was chosen, the separate call gets 61 of 68 right. Every miss is a question about the company that was taken as one about the customer. No data leaks then: row-level security still returns only the customer's own rows, but their own figure is shown as if it were the company's.

Last run (2026-12-23, Qwen 3.5-4B):

| Set | Right | Hop P50 / P95 | LLM calls per question |
|---|---|---|---|
| `live` | 71/75 | 6.0 s / 18.0 s | 3.2 |
| `holdout` | 37/40 | 4.9 s / 11.4 s | 3.4 |
| `holdout_broad` | 21/27, 78/94 facts | 10.1 s / 13.8 s | 3.7 |

The holdout sets were used to find general weaknesses (plan measures, the writer, refusals), so their scores are tuned on; a clean score needs a new frozen set. Qwen's reasoning is off, except when it repairs a failed query.

### 4.10 Conversations, feedback and logs

The Backend saves every finished turn, including refused, blocked and failed ones, with everything that happened behind it. If saving fails, the user still gets the answer.

| Table | One row per | Holds |
|---|---|---|
| `memory.conversations` | conversation | owner, times, rating, summary of its older turns |
| `memory.conversation_history` | turn | question, answer, thumbs, totals (time, tokens, cost), versions of the documents, database, models and settings |
| `memory.user_facts` | fact | what the user said about themselves (subject, fact, when it changed); at most 20 per user, latest wins |
| `logs.steps` | step of a turn | guard, route, search, LLM call, check, SQL part or SQL query: input, output, time, tokens, cost |
| `logs.retrieved_passages` | passage found | rank at each search stage, became a source or not, cited or not |
| `logs.judgements` | judged turn | rationale, pass or fail, cause |

- **Feedback:** thumbs up or down for every answer, and a rating of the conversation (good, bad, or skip) when the user ends it with "New conversation" or "Log out".
- **End of a conversation:** when the user starts a new one, logs out or closes the page. It stays stored, but can't be reopened.
- **Memory:** with every message, the model gets a summary of the previous conversations, a summary of this one's older turns, and the latest 5 turns word for word. At turn 15 that is a summary of turns 1 to 9, and turns 10 to 14. The messages are numbered, so that the model doesn't have to guess which one was the first or the last.
- **Answers from memory:** the model first says which message is meant, copies it, answers, and only then judges whether the memory had the answer.
- **Summaries** are lists of short notes: facts about the user, and questions with their results. The LLM labels what is in the new turns; code keeps what matters, so an old note can't get lost by being rewritten. A new fact replaces the one it contradicts. They are written in the background, or before the next answer if one isn't ready yet, so no turn is missing.
- **What the memory can't do:** change who the user is or what they may see. That comes only from the login token, and what users say about it is compared with that token. Blocked messages are never remembered.
- **Access:** row-level security limits `memory` to the signed-in user; someone else's conversation looks like one that doesn't exist. The Backend can only add to `logs`, never read it.
- **Rebuilding a prompt:** full prompts are not stored. Each turn keeps the prompt version (a hash) and the commit, and each step its input.

**Langfuse** (cloud) gets one trace per turn with every step: times, time to first token, input, output, cached (KV cache) and reasoning tokens, estimated cost, context window used, versions, and the thumbs. It gets numbers and random IDs only; no question, answer, passage, SQL or username leaves the computer. It needs `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY` and `LANGFUSE_BASE_URL` in `.env`; without them nothing is sent.

How to read the numbers:
- Cost is an estimate, as if Qwen were hosted: OpenRouter's price for Qwen3.5-9B, because it doesn't offer the 4B model we run.
- Time to first token is per LLM call. The user sees an answer only once it is checked, so what they wait is the total time.
- Memory and reasoning tokens are counted with Qwen's own tokenizer, because llama.cpp doesn't report them.

`scripts/setup_memory_db.py` creates the tables, and `scripts/test_conversations.py` tests the bookkeeping with a fake LLM (107 checks). `scripts/test_memory.py` tests the memory with the real models: 92/101 answers from memory (69 before the messages were numbered), 27/32 on questions written afterwards (15 before), 10/10 summaries, and 13/13 replies in two long conversations. Claims about who the user is: 100/101. Most misses are "What did I ask before this?", which the model sometimes answers with all earlier questions.

The LLM calls that run outside a turn, for summaries and document descriptions, are in `logs.background_calls`.

#### Judge

`uv run judge` scores saved answers (`src/judge/`). It is a batch job, meant for the end of the day, and not scheduled yet. Nobody waits for it, and answering a message doesn't depend on it.

1. It takes answers of ended conversations that have no score yet, with the passages and query results the assistant had.
2. Qwen lists every claim of the answer with the evidence for it, writes a rationale, and then says yes or no to three things: faithful, relevant, complete. It passes only if all three are yes, and one unsupported claim makes it unfaithful.
3. If it fails, or the user gave a thumbs down, a second call looks for the cause.

The judge doesn't see the thumbs when it scores, so the two can be compared. It asks Qwen directly, without the gateway's fallback, so no saved conversation leaves the computer. Blocked messages, small talk, failures and answers from memory alone are not judged.

`scripts/test_judge.py` checks the judge itself, on 105 answers whose right verdict is known, with real passages and query results: 100 right. It passed 1 of 63 wrong answers and failed 4 of 42 right ones, three of them answers that say the information isn't there. It takes about 7 s per answer.

To improve later (decided, not built):
- **Fine-tune the judge with LoRA.** The training data is the users' own ratings: the question, the answer, and whether it got a thumbs up or down. No reason is needed. Each round uses the latest rated messages, 50 up and 50 down picked at random from them, so it can be repeated as new ratings come in. The adapter is used by the judge only. The 105 cases of `scripts/test_judge.py` are never trained on: they show whether the new judge is better than the old one.
- **Train our own router.** Either fine-tune a decision model, or train a small BERT classifier (fully or with LoRA) on our own questions. It gives a class and its probabilities in one pass on the CPU, so routing never waits for Qwen. It needs about 1,000 new training questions: the 271 test questions are never used for training. Qwen stays the second opinion when it is unsure. A document on a new topic means new questions and training again, while now only the overview has to change.
- **Choose the documents first.** With many documents, a decision model could pick the likely ones from their descriptions before the search.

### 4.11 Versions of prompts, data and scores

A score only means something together with the exact prompt and data it was measured on. So all three are kept in MLflow, by a service of their own (`src/prompt_tracking/`). It runs locally, and its page is http://127.0.0.1:5000.

- **Prompts:** they stay in the code. Each has an ID, `<service>.<stage>.<action>`, and a changed text becomes a new version when the service starts. Every LLM call is logged with the ID and version of its prompt.
- **Data:** every edit becomes a new version by itself, with the lines that were added and removed. Going back to an earlier content gives that version again.

| Data | What a version holds | When a change is recorded |
|---|---|---|
| Test questions, `evals/<name>.jsonl` | every question with its expected result | when the service starts, and with every score |
| `documents-in-use` | ID, version, file fingerprint, audience and description of each document; the PDFs of all versions stay in the object storage | also right after a document is ingested or deleted |
| `northwind-database` | rows and a fingerprint per table, columns, descriptions and row-level security rules; not the rows themselves | also right after a setup script |

- **Scores:** the test scripts save each result with the versions of the prompts and data it depends on, the Git commit and the list of misses. If one of the versions can't be found, the score isn't saved. Compare two scores only if their data versions are the same.

`GET http://127.0.0.1:8010/data` and `/prompts` list the current versions. In MLflow, the history of the data is in the experiment `data-versions`.

| Prompt ID | What it does |
|---|---|
| `chat.input.understand` | Make the message complete, split it, and see what is missing (one call) |
| `chat.input.agent` | The input agent, with tools (`INPUT_FLOW=agent`) |
| `chat.input.rewrite` | Make the latest message understandable on its own, with the memory |
| `chat.input.split` | One related request or several separate ones? |
| `chat.input.route` | Documents, orders, the conversation or other? One letter |
| `chat.input.clarify` | Does a question name everything its answer depends on? |
| `chat.memory.answer` | Answer from the conversations, short |
| `chat.memory.summarize` | Add turns to a summary, in the background |
| `chat.documents.reuse` | Does an earlier answer fit this question? One letter |
| `chat.documents.rewrite` | Ask the same in other words, for a second search (`REWRITE=true` only) |
| `chat.documents.answer` | Judge the sources and write the answer with quotes and citations |
| `chat.documents.verify_answer` | Does the answer fit the question and the sources? |
| `chat.output.combine` | Write the answers to several questions as one reply |
| `sql.scope.check` | Is a customer asking about other customers? Before the plan |
| `sql.reuse.judge` | Does an earlier query answer this question? One letter |
| `sql.plan.lookups` | Decide what to look up, and in which tables |
| `sql.plan.more_tables` | Find the tables the agent is missing |
| `sql.agent.answer` | Write queries and check that their results answer the question |
| `sql.answer.write` | Write the answer from the question and the query results only |
| `ingestion.document.describe` | Describe an uploaded document, for the admin to review |
| `judge.answer.score` | Judge a saved answer: rationale, then three yes/no scores |
| `judge.answer.cause` | Find what went wrong with an answer that failed or got a thumbs down |
| `decision.scope.check` | The customer check by OpenDecider-nano. Off by default |
| `embedding.query.prefix` | Put before every question that is embedded for a search |

Every answer is also stored with the versions of the documents, database, models and settings behind it, so that a bad answer can be traced to exactly what produced it.

### 4.12 Monitoring

| Program | What it holds | Port |
|---|---|---|
| **Prometheus** | numbers over time: which services are up, requests, response times, tokens, cost, guard decisions, how full the context window gets, GPU, RAM and CPU | 9090 |
| **Loki**, filled by **Alloy** | what the services print, and the track of every message: one line per stage | 3100, 12345 |
| **Grafana** | the dashboard and the alerts, over Prometheus, Loki and PostgreSQL | 3000 |

They are in `src/monitoring/`, with their settings in `config/`. The assistant works without them. Sign in to http://localhost:3000 as `admin`, with `GRAFANA_ADMIN_PASSWORD` from `.env`.

- **What goes where:** what belongs to one message is in PostgreSQL; what belongs to a service or the computer is in Prometheus; what a service prints is in Loki. Test scores and versions are in MLflow, and the steps of one message can be viewed in Langfuse.
- **Track of a message:** each stage writes one line as soon as it ends (`src/monitoring/track.py`), so a message can be followed while it is being answered. All its lines share an ID of 8 characters; typed into *Message* at the top of the dashboard, it shows only that message.

| Stage | Blue: went well | Yellow | Red |
|---|---|---|---|
| message received | role and length | | |
| security guard | passed | blocked, or a score of at least half the limit | guard down |
| rewrite and split | number of parts | | no result |
| router | the place, and how sure | unsure | model down |
| similar question | found or not; led to the answer | did not lead to an answer, so the normal way was taken | search failed |
| path | from the memory, starting from a similar question, or the normal way | | |
| customer check | only the customer's own data | refused: about other customers | no result |
| documents | answered from N sources | only after searching again, or nothing found | service down |
| database | answered with N queries | a query was corrected, not confirmed, refused, or not in the data | no answer, or service down |
| memory | answered | not in the memory, so the router tries another place | service down |
| answer | time, tokens, how full the context window was | backup model, context window over 75%, or the user left | failed, or context window exceeded |
| saved | conversation and turn | | not saved |

Grey lines say what is being done right now.

- **No texts:** Grafana's database login sees only views with numbers (`scripts/setup_monitoring_db.py`), and the services don't log messages or answers. The last line of a track has the conversation ID and turn, under which the texts are in PostgreSQL. The one exception is an unexpected crash, whose error text may quote a value.
- **Alerts** are only shown inside Grafana:

| Alert | When |
|---|---|
| The local model doesn't work | Qwen gives no answer for 30 seconds |
| Questions went to OpenRouter | any call in 10 minutes |
| A service is down | no answer for 1 minute |
| The context window is almost full | an LLM call used more than 90% |
| Many messages look like attacks | the guard stopped more than 3 in 10 minutes |
| An unsafe query was stopped | any in 10 minutes |
| Many failed sign-ins | more than 10 in 10 minutes |
| Many thumbs down | more than 5 in 24 hours |
| Answers are slow | half of those in 30 minutes took more than 1 minute |
| Answers fail | more than 2 in 10 minutes |
| GPU memory is almost full | over 95% for 5 minutes |
| Many errors in the logs | more than 20 in 10 minutes |

### 4.13 Running it

After the one-time setup below, with PostgreSQL running, one command starts everything (from `poc/`):

```
uv run python scripts/start_all.py
```

It starts the services in the right order, waits until each one answers (about 70 seconds in total), and shows the address of the page. Ctrl+C stops them all. Each service stays its own process; its output is in `storage/logs/<service>.log`. If a port is already in use, nothing is started.

Each service can also be started on its own:

| Service | Command (from `poc/`) | Port |
|---|---|---|
| Vector DB (Qdrant) | `uv run vectordb-svc` | 6333 |
| Embedding Service | `uv run embedding-svc` | 8001 |
| Qwen (llama-server) | `uv run qwen-svc` | 8080 |
| LLM Gateway | `uv run gateway-svc` | 8003 |
| Reranker Service | `uv run reranker-svc` | 8002 |
| Guard Service | `uv run guard-svc` | 8006 |
| Decision Service (off: not used now) | `uv run decision-svc` | 8007 |
| Decision Gateway (off: not used now) | `uv run decision-gateway-svc` | 8009 |
| SQL Agent Service | `uv run sql-agent-svc` | 8008 |
| Chat Service | `uv run chat-svc` | 8005 |
| Ingestion Service | `uv run ingestion-svc` | 8004 |
| Prompt Tracking, with MLflow | `uv run prompt-tracking-svc` | 8010, 5000 |
| Backend | `uv run poc` | 8000 |
| Prometheus, Loki, Alloy, Grafana | `uv run prometheus-svc`, `loki-svc`, `alloy-svc`, `grafana-svc` | 9090, 3100, 12345, 3000 |
| Frontend | `npm run dev` (from `poc/src/frontend/`, after `npm install`) | 5173 |

`uv run python scripts/test_guard_and_router.py` measures the guards and the router on labelled examples (`--compare-fallback` also asks the fallback LLM on OpenRouter).

The measurement scripts print a progress bar and keep the latest status in `storage/progress.txt`.

One-time setup:

- `uv run python scripts/setup_documents_db.py`: creates the registry tables.
- `uv run python scripts/setup_memory_db.py`: creates the conversation tables. `scripts/test_conversations.py` tests them (no models needed).
- `uv run python scripts/setup_sql_agent_role.py`: creates the SQL agent's read-only database role. Run it again after `setup_db.py`.
- `uv run python scripts/setup_monitoring_db.py`: creates the limited database logins of Grafana and the judge. Run it after `setup_memory_db.py`.
- `uv run python scripts/install_monitoring.py`: downloads Prometheus, Loki, Alloy and Grafana (about 780 MB) into `storage/monitoring` and checks them against their published checksums. Without it, everything else still runs.
- `uv run python scripts/seed_documents.py`: ingests the four PDFs through the same API. Stripe Shop Terms → `all`; the others → `staff`.
- `uv run python scripts/verify_ingestion.py`: checks the result. Embedded texts fit in 512 tokens, every searchable node is stored with the right vectors, every `chunk_id` resolves in storage, each section is found by its own title in the keyword top 10, and the text re-scan finds nothing. Then it lists the PDF lines the coverage check didn't find (`--no-coverage` skips this).
