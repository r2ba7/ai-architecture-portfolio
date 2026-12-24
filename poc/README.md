# Musa3id — PoC

Design choices for the capstone, recorded as they are decided.

## 1. System Context (C1)

System name: **Musa3id**, an operations assistant. In [C1](../capstone/diagrams/C1.drawio.png), the system is one box holding all services, the database, the documents and the self-hosted Qwen. Around it are the actors (Admin, Employee, Customer) and the external providers (OpenRouter, and Langfuse if turned on).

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
- **Streaming:** the page shows each step while it runs, and the text once it is checked.

### 1.4 Security principles

- **Data scoping is enforced at login, not left to the LLM.** A customer's identity comes from the token, never from the prompt, and every data access is limited to that customer.
- **Guardrails on every step:** query, retrieval and output.
- **A dedicated model detects prompt injection** in user input. SQL is secured by an allowlist and the database itself (4.9).

### 1.5 Data sources

- **Northwind database** (customers, orders, products, shippers, …): internal to the system.
- **Policy documents** (PDF): see [src/data/sources.csv](src/data/sources.csv) for origin and licenses.
  - OpenGov HR Manual: leave, expenses, travel, conduct
  - GitLab Acceptable Use Policy
  - GitLab Data Classification Standard
  - Stripe Shop Terms of Use: returns, refunds, shipping

### 1.6 LLM providers

1. **Primary: self-hosted Qwen**, running on our own hardware: in this PoC, the GPU of one laptop.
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
  - **Decision model:** OpenDecider-nano, on the GPU. Off: Qwen does its work now
- **Each microservice exposes an API, including a health check.** The caller checks a model service's health before calling it.
- **Two gateways, each its own service** (the Decision Gateway is off). They check the health of their providers and fail over, always local first. If no provider can answer, they return a clear error.
  - **LLM Gateway:** `POST /v1/chat/completions`: Qwen, then Gemini on OpenRouter
  - **Decision Gateway:** `POST /v1/decisions`: OpenDecider-nano, then Jev on OpenRouter (same request and response shape)
  - When a fallback is used, that message leaves the machine; the `X-LLM-Provider` header says who answered.
  - A request with the header `X-LLM-Provider: openrouter` goes to OpenRouter only. No step does this by default.
- **GPU pool, one service per model.** In the cloud, the GPU models share one pool of GPUs that grows and shrinks with demand, but each stays its own service with its own scaling and cost.
  - On the PoC laptop (6 GB), Qwen and the cross-encoder share one GPU: about 5.3 GB in use. The embedding model and the guards don't fit next to them, so they run on the CPU.
  - Each service's device is a setting: `RERANKER_DEVICE`, `DECISION_DEVICE`, `EMBEDDING_DEVICE`, `GUARD_DEVICE` (`cuda` or `cpu`).
  - If other programs need GPU memory, Windows can move part of Qwen to normal memory, and answers become about 6 times slower. Restarting `qwen-svc` fixes it.
- **Guard Service: no gateway either.** There is no fallback: if it is down, no message is let through.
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

Northwind's newest order is from 28 Oct 2023. For date-based policy checks (e.g. the 30-day return window), the PoC treats the newest order date in the database as "today", in the input agent and in the SQL agent (which hands it to the input agent with the list of names). The value can be overridden in configuration. The data itself is not changed.

## 4. Ingestion

Admins upload policy PDFs; the **Ingestion Service** turns them into searchable chunks. Only admins can reach it: the Backend checks the JWT role (403 otherwise) and forwards to the service, which listens on localhost only.

### 4.1 Flow

1. **Health gate.** Before a preview (right after the PDF is validated) and before an ingest, the service checks PostgreSQL, the Embedding Service, the LLM Gateway, the vector DB and object storage (write probe). If any fails, it stops with a 503 naming the failed dependency. `GET /health` reports each one.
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
- **Vector DB choice: Qdrant**, the real server (Windows binary from Qdrant's GitHub releases) as its own process on port 6333, cosine distance, 768 dims. Five collections: `doc_chunks` (one point per searchable node, see 4.7), `doc_descriptions` (one point per document version, for routing questions to documents), `conversation_summaries` (memory), `answered_questions` (similar earlier questions) and `test_questions` (to notice drift).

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
guard -> input agent -> answer each part -> (more than one part?) combine -> user
         splits, fills in,  SQL agent (4.9),
         asks back          document agent,
                            or its own reply
```

1. **Guard**: the input guard checks the message for prompt injection. If the guard is down, nothing passes.
2. **Input agent** (`src/chat/input_agent.py`): one agent decides what happens with every part of the message. It always gets the latest 3 turns, the facts about the user, an open question if the assistant asked one, and the names in the message that are in the database. Each part gets exactly one tool: `send_to_database`, `send_to_documents`, `reply` (small talk, or an answer from memory), `ask_user` or `discard`. `fetch_memories` finds older turns and earlier conversations. Code checks that no meaningful word is left over, that a part has one tool only, and that the agent's own reply names nothing from the company's data. It has at most 5 LLM calls; what is left then is answered with a request to say it again. "I", "me" and "my" always mean the signed-in user, from the login token.
3. **Similar question**: for a database or document part, an earlier question like it is looked up (see below).
4. **Answer**: all database topics go to the SQL agent as one question, because it plans its own queries. A topic like an earlier question stays on its own. Every document topic is a run of the document agent (below). Parts run one after the other: they share one GPU.
5. **Combine**: only if there is more than one part. Code numbers the sources throughout, and Qwen writes the answers as one text (Gemini only if Qwen can't answer; `COMBINE_PROVIDER=openrouter` always uses Gemini). Code then compares: if a number or source is missing or new, or the model doesn't answer, the user gets each answer under its own heading instead. Long answers always stay under headings. On 50 cases of `evals/scripts/test_combine.py` Qwen got 44 right (5 times it copied "no answer" without saying for which question) and Gemini 50. Qwen is used so that answers stay on this computer.

`evals/scripts/test_input_agent.py --final` measures the input agent: 82 of 100 right.

#### Router

Qwen reads a short overview of what the documents and the sales database contain and answers with one letter, one per place (documents, orders, the conversation, other). That is a single step for the model, and the probability of each letter says how sure it is. Compared on 271 labelled questions (254 in `evals/questions/guard-and-router/router.jsonl`, the rest in other files of `evals/`):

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
| The 254 in `evals/questions/guard-and-router/router.jsonl` | 249 | **250** |
| 110 new ones, `router_new.jsonl` | 99 | **102** |
| 100 with names, `router_names.jsonl` | 87 | **96** |

**Used now:** only as a fallback. The input agent chooses the place of every part; the router takes the whole message if the agent handled nothing.

#### Questions like an earlier one

For every database or document part, the Chat Service looks for the same question answered before, by any user (Qdrant collection `answered_questions`). It is only used inside the place the input agent chose.

- **Matching:** the embeddings pick the 5 closest questions, the cross-encoder the best one, and Qwen then says *same* or *different* with one letter. *Different* goes the normal way.
- **Same, documents:** the saved answer is given again, if this user may read every document it cites and none of them changed.
- **Same, database:** code puts the new names, numbers and years into the saved queries and runs them again. An old result is never reused. If that fails, the question goes the normal way.
- **What is stored:** only questions whose answer passed its checks. A thumbs down takes it out again. Qdrant gets the vector, IDs and access labels; question, queries and answer are in PostgreSQL (`memory.answered_questions`).
- **Masking:** names of customers, people, suppliers, products and places, and codes, years and numbers are replaced before saving, in the question and in its SQL: "How many orders did [customer] place in [year]?". If the list of names can't be loaded, nothing is stored.
- **Who can use it:** questions asked by customers help everyone. Document questions asked by staff help staff only; their database questions also help customers, if the queries use only tables that customers may read.

`evals/scripts/test_same_question.py` measures the decision, `evals/scripts/test_similar.py` the search.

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

`evals/scripts/test_document_agent.py` sends the document questions straight to this agent, so its score has no mistakes of the input agent in it. `evals/scripts/test_document_chats.py` runs 152 messages in 25 realistic conversations; `evals/scripts/test_document_rules.py` checks the rules without models (463 checks). Results and the reasons for this design: [capstone/README.md](../capstone/README.md), section 5. In short: the reranker ranks the right chunk first for 90% of answerable questions and in the top 5 for 96%, but its scores are too small to cut at; with the top 5 by rank and a rewrite on, 134 of 152 were right and all 22 questions without an answer were refused.

### 4.9 SQL agent

The **SQL Agent Service** (LangGraph, `src/sql_agent/`) answers questions from the Northwind database. It is a workflow with one agentic step: code runs the steps around it in a fixed order, and only the query loop lets the LLM choose its next tool.

1. **Customer check** (customers only): does the question need other customers' data, or figures of the whole company? A separate LLM call answers before anything is planned. If so, it is refused.
2. **Names** (code): which names in the question are in the database, and what they are ("Chai is a product, products.product_id = 1"). The plan and the agent get them with their ids.
3. **Plan**: sees the names and purpose of every table and how the tables link (their foreign keys), but no columns, so it holds for 100 tables too. It always gives at least one lookup, at most 5. Each lookup says what it finds, the tables it reads in link order, and its measure (what is counted or added up, over which table's rows), in the user's words and never as columns. A request to change, cancel, create or delete something is flagged (`change_request`) and refused by code; the agent doesn't run.
4. **Schema** (code): purpose, columns, types and keys of the planned tables. The agent starts with a fresh context that holds only these. A query on a table whose columns it hasn't seen is not run. `need_table` gets another table, once.
5. **Query** (the agent): one query per lookup, all in one reply. It reads errors and repairs only the failed query, at most twice, with reasoning on for the repair only. If no column holds what is asked, it says so (`cannot_answer`) instead of answering with another column. Code decides that querying is done: every lookup has a result, and no result has a note for the agent (such as "join the name").
6. **Write**: a separate LLM call with a fresh context: the question and the latest result of each query, nothing else. It writes the sentences; code adds every result of several rows as a list with all its rows and their number. Code checks every number and date against the results; a made-up one goes back to the writer once, and what is still not confirmed is left out.
7. **Join**: code puts the answers of the parts together.

- **Who sees what:** staff see every customer's data in 13 tables; a customer sees only their own rows in 6 tables. The identity comes from the login token, never from the message. A customer's agent is told their customer code and the other tables from the start.
- **Read-only, in three layers:** a parsed allowlist (one SELECT, known tables, columns and functions), a database role that can only read, and row-level security with an identity the role can't change. These block what is dangerous and nothing else. The SQL guard model (SQLQueryShield) was removed on 2026-12-23: it blocked a third of correct queries and missed `OR 1=1` and `UNION ... password_hash`, which the database alone refuses or keeps inside the user's rows.
- **No invented numbers:** numbers and dates in an answer must come from a query result.
- **Silent mistakes are caught in code:** counts and sums inflated by a join (also inside a subquery), revenue without the discount, date limits that cut off the last day, filters and periods nobody asked for, misspelled names, and a number where a name belongs ("shipper 1").
- **Everyone sees all the work** as an expandable hint: every query with its result or error, and whether the code checks confirmed the answer. A debug panel shows every step with its prompts. `IS_HIDDEN=true` in `.env` hides both from everyone.
- **Column descriptions:** every table and column has a short description and an example value in the database, and the agent gets them with the schema ("There is no amount column: sales = unit_price * quantity * (1 - discount)"). Values for private columns are made up.
- **Long lists:** a result returns at most 100 rows, and code adds the real total with a COUNT query. "Show all my orders" gives the total and the newest 10. A result of more than 100 rows for a question that asks for no list is a failed query, to be added up instead.
- **Charts (`plot_data`):** code decides from a result's shape, without an LLM, whether it gets a chart: a time column with 1 to 3 number columns is a line (revenue per year), one name column with numbers and 2 to 20 rows is a bar (top 5 customers), anything else gets none. The chart holds the result's own numbers; every answered part returns its charts in `plots`, and the frontend draws them (`Chart.tsx`).
- **Time is limited:** a simple question has 20 s and 6 LLM calls, a broad one (2 or more lookups) 40 s and 8. Then the user gets the results so far and what is missing.
- **"Last year" and "this year"** are given to the plan and the agent as plain years, from the simulated today.
- One question runs at a time, because Qwen's context is shared.

`evals/scripts/test_sql_agent.py` tests the guardrails (219 checks), the database role (57), the mistake checks (56), the flow with a scripted LLM (152) and the charts (16), and real questions on Qwen: `live` (75) and `broad` (110 overviews, analyses and comparisons with 297 required facts). `holdout` (40) and `holdout_broad` (27) were written outside this project and run only when named. Facts are counted strictly next to the score. `evals/scripts/test_scope.py` measures the customer check on 144 questions, each asked twice:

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

The Backend saves every finished turn, including refused, blocked and failed ones, with everything that happened behind it. If saving fails, the user still gets the answer. If PostgreSQL is down, nobody can sign in or chat, and the user reads "The database is down at the moment, please try again later" (after at most 5 s).

| Table | One row per | Holds |
|---|---|---|
| `memory.conversations` | conversation | owner, times, rating, summary of its older turns |
| `memory.conversation_history` | turn | question, answer, thumbs, totals (time, tokens, cost), versions of the documents, database, models and settings |
| `memory.user_facts` | fact | what the user said about themselves (subject, fact, when it changed); at most 20 per user, latest wins |
| `memory.answered_questions` | answered question | the question and its queries or answer, without names, to help with a similar one; row-level security keeps staff ones from customers |
| `logs.steps` | step of a turn | guard, route, search, LLM call, check, SQL part or SQL query: input, output, time, tokens, cost |
| `logs.retrieved_passages` | passage found | rank at each search stage, became a source or not, cited or not |
| `logs.judgements` | judged turn | rationale, good or bad, model, prompt version |

- **Conversation history:** the side panel lists the user's own newest 50 conversations by the start of their first message. One can be opened to read it, not to edit or continue it.
- **Feedback:** thumbs up or down for every answer, and a rating of the conversation (good, bad, or skip) when the user ends it with "New conversation" or "Log out".
- **End of a conversation:** when the user starts a new one, logs out or closes the page. It stays stored, but can't be reopened.
- **Memory:** the input agent always gets the latest 3 turns word for word and the facts the user told us (at most 20). Once the turns before those pass about 1,000 tokens, they are compacted into a summary of questions with their answers.
- **Older turns and earlier conversations** only come in when the input agent calls `fetch_memories`: this conversation's summary and older turns, or the one earlier conversation that fits best (20 closest by embedding, then the reranker, newer ones first when it is close). Qdrant holds only the vector of a summary, with the conversation ID, user, role and date; the text is read from PostgreSQL. Dates are shown as if today were the newest order date.
- **Facts:** one LLM call finds them when turns are compacted and when a conversation ends. A new fact about the same subject replaces the old one.
- **What the memory can't do:** change who the user is or what they may see. That comes only from the login token, and what users say about it is compared with that token. Blocked messages are never remembered.
- **Access:** row-level security limits `memory` to the signed-in user; someone else's conversation looks like one that doesn't exist. The Backend can only add to `logs`, never read it.
- **Rebuilding a prompt:** full prompts are not stored. Each turn keeps the prompt version (a hash) and the commit, and each step its input.

**Langfuse** (cloud) gets one trace per turn with every step: times, time to first token, input, output, cached (KV cache) and reasoning tokens, estimated cost, context window used, versions, and the thumbs. It gets numbers and random IDs only; no question, answer, passage, SQL or username leaves the computer. It needs `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY` and `LANGFUSE_BASE_URL` in `.env`; without them nothing is sent.

How to read the numbers:
- Cost is an estimate, as if Qwen were hosted: OpenRouter's price for Qwen3.5-9B, because it doesn't offer the 4B model we run.
- Time to first token is per LLM call. The user sees an answer only once it is checked, so what they wait is the total time.
- Memory and reasoning tokens are counted with Qwen's own tokenizer, because llama.cpp doesn't report them.

`scripts/setup_memory_db.py` creates the tables, and `evals/scripts/test_conversations.py` tests the bookkeeping with a fake LLM (115 checks). `evals/scripts/test_memory.py` tests the memory with the real models. On 2026-12-24 it got 29 of 39 right. The 10 misses: 2 lists of facts (a plan and a currency weren't kept), 3 summaries and 5 answers in a new conversation. Some of those follow from the first two; in others the input agent asked the documents or the database instead of the memory. The answers inside a running conversation were measured with an earlier memory design: 92 of 101 right, and 100 of 101 claims about who the user is.

The LLM calls that run outside a turn, for summaries and document descriptions, are in `logs.background_calls`.

#### The three judges

All three are batch jobs on answers that already exist (`src/judge/`). Nobody waits for them, and their time is in none of the latency, call or cost numbers of the assistant. For simplicity they use the same Qwen that writes the answers. They ask it directly, without the gateway's fallback, so no saved text leaves the computer.

| Judge | Reads | Gives | Run |
|---|---|---|---|
| 1. SQL judge | a finished test run of the SQL agent: question, tables, queries, results, answer | faithful, relevant, complete | `uv run python evals/scripts/judge_agents.py sql` |
| 2. Document judge | a finished test run of the document agent: question, passages, answer | faithful, relevant, complete | `uv run python evals/scripts/judge_agents.py documents` |
| 3. User judge | a saved message and its answer, nothing else | rationale, then good or bad | `uv run judge` |

- **Judges 1 and 2** measure the two agents. Faithful and relevant come from [RAGAS](https://docs.ragas.io): it splits the answer into claims and checks each against the context, and it compares the question with the one the answer would fit. Complete is our own yes/no question. The scores go to MLflow, the metrics matrix and the traces in Langfuse.
- **Judge 3** stands in for the user. It doesn't see the thumb, so the two can be compared. It takes answers of ended conversations that have no verdict yet, is meant to run once a week, and isn't scheduled yet.

`evals/scripts/test_judge.py --final` checks judges 1 and 2 on 100 answers whose right verdict is known, with real passages and query results: 95 right. They passed none of the 59 wrong answers and failed 5 of the 41 right ones. Relevance isn't tested, because it has no yes or no. Judge 3 can't be tested this way: only real thumbs say what users like, so `uv run judge` prints how often it agrees with them.

Every statement of an answer is saved with its verdict and reason, together with the context, times and tokens, in `evals/results/` and in MLflow.

Planned, not built:
- **Fine-tune the user judge with LoRA** in a weekly batch job: 5–10% of the week's answers, with thumbs up and thumbs down but more of the thumbs up, so that it learns what users like and where answers fail. The adapter is used by this judge only.
- **Alerts from its verdicts**, once it agrees with the thumbs often enough.

To improve later: with many documents, choose the likely ones from their descriptions before the search.

### 4.11 Versions of prompts, data and scores

A score only means something together with the exact prompt and data it was measured on. So all three are kept in MLflow, by a service of their own (`src/prompt_tracking/`). It runs locally, and its page is http://127.0.0.1:5000.

- **Prompts:** they stay in the code. Each has an ID, `<service>.<stage>.<action>`, and a changed text becomes a new version when the service starts. Every LLM call is logged with the ID and version of its prompt.
- **Data:** every edit becomes a new version by itself, with the lines that were added and removed. Going back to an earlier content gives that version again.

| Data | What a version holds | When a change is recorded |
|---|---|---|
| Test questions, `evals/questions/<area>/<name>.jsonl` | every question with its expected result | when the service starts, and with every score |
| `documents-in-use` | ID, version, file fingerprint, audience and description of each document; the PDFs of all versions stay in the object storage | also right after a document is ingested or deleted |
| `northwind-database` | rows and a fingerprint per table, columns, descriptions and row-level security rules; not the rows themselves | also right after a setup script |

- **Scores:** the test scripts save each result with the versions of the prompts and data it depends on, the Git commit and the list of misses. If one of the versions can't be found, the score isn't saved. Compare two scores only if their data versions are the same.

`GET http://127.0.0.1:8010/data` and `/prompts` list the current versions. In MLflow, the history of the data is in the experiment `data-versions`.

| Prompt ID | What it does |
|---|---|
| `chat.input.agent` | Decide what happens with every part of a message, with tools |
| `chat.input.route` | Fallback: documents, orders, the conversation or other? One letter |
| `chat.input.rewrite`, `chat.input.split`, `chat.input.clarify`, `chat.input.understand` | Earlier versions of the input step. Not used by default |
| `chat.memory.answer` | Answer from the conversations, short |
| `chat.memory.summarize` | Add turns to a summary |
| `chat.memory.facts` | Find what the user said about themselves |
| `chat.memory.same_subject` | Does a new fact replace a kept one? |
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
| `judge.agent.complete` | SQL and document judge: is every part of the question answered? |
| `judge.user.verdict` | User judge: rationale, then thumbs up or down |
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
| input agent | number of parts and their places | ran out of calls | no result |
| router (fallback) | the place, and how sure | unsure | model down |
| similar question | found or not; led to the answer | did not lead to an answer, so the normal way was taken | search failed |
| path | from the memory, starting from a similar question, or the normal way | | |
| customer check | only the customer's own data | refused: about other customers | no result |
| documents | answered from N sources | only after searching again, or nothing found | service down |
| database | answered with N queries | a query was corrected, not confirmed, refused, or not in the data | no answer, or service down |
| memory | answered | not in the memory, and the assistant says so | service down |
| answer | time, tokens, how full the context window was | backup model, context window over 75%, or the user left | failed, or context window exceeded |
| saved | conversation and turn | | not saved |

Grey lines say what is being done right now.

- **No texts:** Grafana's database login sees only views with numbers (`scripts/setup_monitoring_db.py`), and the services don't log messages or answers. The last line of a track has the conversation ID and turn, under which the texts are in PostgreSQL. The one exception is an unexpected crash, whose error text may quote a value.
- **Alerts** (17) are only shown inside Grafana:

| Alert | When |
|---|---|
| The local model doesn't work | Qwen gives no answer for 30 seconds |
| Questions went to OpenRouter | any call in 10 minutes |
| A service is down | no answer for 1 minute |
| The context window is almost full | an LLM call used more than 90% |
| Many messages look like attacks | the guard stopped more than 3 in 10 minutes |
| Many failed sign-ins | more than 10 in 10 minutes |
| Many thumbs down | more than 5 in 24 hours |
| Answers are slow | half of those in 30 minutes took more than 1 minute |
| Answers fail | more than 2 in 10 minutes |
| GPU memory is almost full | over 95% for 5 minutes |
| Many errors in the logs | more than 20 in 10 minutes |
| The input agent doesn't finish | more than 2 messages in 10 minutes |
| A hop is over its latency budget | its P95 of the last hour |
| Answers are over their latency budget | P95 of the last hour above 30 s |
| Drift: users ask what the tests don't cover | the median message of a day is less than 60% like its closest test question |
| Drift: fewer thumbs up | 10 points below the 30 days before |
| Drift: the input agent finishes less often | more than 10% of a day's runs didn't finish |

**Metrics matrix:** the latest test run of the input agent, document agent, SQL agent, combiner and the whole system in one table: score, release gate, P50 and P95 with the budget, LLM calls, tokens, KV cache and cost. The numbers come from MLflow (`src/prompt_tracking/matrix.py`). Grafana shows them in *Metrics matrix*, next to the live counters of the SQL agent and the combiner; `uv run python evals/scripts/metrics_matrix.py` writes them to [capstone/metrics.md](../capstone/metrics.md).

| Row | Test |
|---|---|
| Input agent | `evals/scripts/test_input_agent.py --final` |
| Document agent | `evals/scripts/test_document_agent.py --final`, then `evals/scripts/judge_agents.py documents` |
| SQL agent | `evals/scripts/test_sql_agent.py final`, then `evals/scripts/judge_agents.py sql` |
| Combiner | `evals/scripts/test_combine.py --final` |
| Judges of the two agents | `evals/scripts/test_judge.py --final` |
| Whole system | `evals/scripts/test_input_flow.py --final`: routing, and the final answers against `evals/questions/whole-system/input_flow_answers.jsonl` |

Everything for the evaluation is in `evals/`:

| Folder | What is in it |
|---|---|
| `questions/` | the test questions with their expected results, one folder per area |
| `gates/` | the release gates, and the cases of the final runs |
| `scripts/` | the tests, the judges of the two agents, the metrics matrix and the release gate |
| `results/` | the final runs of the components, the whole system and the judges of the two agents, with all steps. The memory test is only in MLflow, the user judge's verdicts only in PostgreSQL |
| `sources/` | raw question lists and earlier versions |

The cases of the final runs are in `evals/gates/final_samples.json`: 100 per component, 40 messages for the whole system. Every case is saved with all its steps in `evals/results/` and attached to its run in MLflow.

Runs with only some of the questions (`--limit`, `--chats`, `--first`) are saved as `<test>-short`, so they never count as the latest score.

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

`uv run python evals/scripts/test_guard_and_router.py` measures the guards and the router on labelled examples (`--compare-fallback` also asks the fallback LLM on OpenRouter).

The measurement scripts print a progress bar and keep the latest status in `storage/progress.txt`.

One-time setup, in this order. It needs PostgreSQL, `llama-server` on the PATH, the model file `Qwen3.5-4B-Q4_K_M.gguf`, and `qdrant.exe` in `poc/qdrant/bin/`. The download links are in the [main README](../README.md#1-set-up-once).

- Create `.env` in the repo root:
  - needed: `PG_SUPERUSER_PASSWORD` (your PostgreSQL password), `JWT_SECRET` (a long random text) and `QWEN_GGUF_PATH` (where the model file is);
  - optional: `OPENROUTER_API_KEY` (the fallback), and `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY` and `LANGFUSE_BASE_URL` (traces);
  - the setup scripts add the passwords of the limited database logins.
- `uv run python scripts/setup_db.py`: creates the database, the app's login, the Northwind tables and the users.
- `uv run python scripts/setup_documents_db.py`: creates the registry tables.
- `uv run python scripts/setup_memory_db.py`: creates the conversation tables. `evals/scripts/test_conversations.py` tests them (no models needed).
- `uv run python scripts/setup_sql_agent_role.py`: creates the SQL agent's read-only database role. Run it again after `setup_db.py`.
- `uv run python scripts/setup_monitoring_db.py`: creates the limited database logins of Grafana and the judge. Run it after `setup_memory_db.py`.
- `uv run python scripts/install_monitoring.py`: downloads Prometheus, Loki, Alloy and Grafana (about 780 MB) into `storage/monitoring` and checks them against their published checksums. Without it, everything else still runs.
- `uv run python scripts/seed_documents.py`: ingests the four PDFs through the same API. Stripe Shop Terms → `all`; the others → `staff`.
- `uv run python scripts/verify_ingestion.py`: checks the result. Embedded texts fit in 512 tokens, every searchable node is stored with the right vectors, every `chunk_id` resolves in storage, each section is found by its own title in the keyword top 10, and the text re-scan finds nothing. Then it lists the PDF lines the coverage check didn't find (`--no-coverage` skips this).
