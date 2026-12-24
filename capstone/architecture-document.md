# Musa3id: Operations Assistant

**Domain:** Operations Assistant. It answers policy questions from company documents and looks up orders, read-only. **Users:** Admin, Employee, Customer.

> Scores and times are from the final test runs of 2026-12-23 and 24. Numbers used to explain a decision, a safeguard or a limit are from earlier tests during development, and so is the memory test. The full table is in [metrics.md](metrics.md). Use cases, the to-do list, limitations and the what-if scenario are in the [supplementary materials](supplementary-materials.md).

---

## A. Framing, Governance & ADRs

### A.1 Problem and business goals

Staff and customers keep asking the same questions: how many days of leave, whether an item can be returned, where an order is. The answers exist, but in long policy PDFs and in a database that most people can't query. A general chatbot is no solution: it makes up rules and doesn't know who may see which data.

| Goal | What it means |
|---|---|
| **G1 Trust** | Every answer should come from a document or a query result. If there is none, the assistant should say so. Not fully enforced yet ([to-do 10](supplementary-materials.md#s1-use-cases-and-to-do-list)) |
| **G2 Privacy** | People see only what their role allows. A customer sees only their own orders |
| **G3 Low cost** | The assistant runs on our own hardware. A cloud model is the backup |
| **G4 Self-service** | Users get an answer in one conversation, without waiting for a colleague |

**In scope:** questions about policies, read-only order lookups, several questions in one message, memory across conversations, document upload by an admin.

**Out of scope:** any change to data, scanned documents (OCR), web crawling, general knowledge.

### A.2 Ranked quality requirements

| Rank | Requirement | Target | How it is measured |
|---|---|---|---|
| 1 | **Security and privacy** | No customer ever sees another customer's rows | Database rights tests (57 checks), row-level security, customer check |
| 2 | **Faithful answers** | No number or quote without a source | Code checks on every answer, test sets, judges |
| 3 | **Availability** | One failed component doesn't stop the rest, except the guard and PostgreSQL | Health checks, fallbacks (C.4) |
| 4 | **Latency** | P95 of a whole answer within 30 s on the PoC laptop (proposed) | Time of every step, P50 and P95 (C.3) |
| 5 | **Cost** | Local first; every cloud call is visible | Tokens and estimated cost per message, alert on fallback |
| 6 | **Ability to change** | Swap a model, prompt or provider without touching the rest | One service per model, gateway, versioned prompts |

When two of them conflict, the higher one wins. Example: a document answer is checked by a second call, which makes it slower but more faithful.

### A.3 Architecture principles

| Principle | Goal |
|---|---|
| **Identity comes from the login token, never from the message.** "I'm an admin" changes nothing | G2 |
| **Code decides, the model fills in.** The order of steps, limits, rights and number checks are code | G1 |
| **Local first, cloud second.** A cloud call is a fallback or an explicit choice, and it is always recorded | G2, G3 |
| **Every model is its own service** with its own health check, so it can be scaled or replaced alone | G3 |
| **No score without versions.** Each result is tied to the exact prompt, test set, documents and database | G1 |

### A.4 Architecture decision records

**ADR-1: Self-hosted model, with a cloud fallback**

- *Options:* cloud API only; self-hosted only; self-hosted first with a fallback.
- *Decision:* Qwen3.5-4B on our own GPU, with Gemini on OpenRouter behind the same gateway.
- *Why:* company data stays on our machine in normal operation, and an outage doesn't stop the service.
- *Consequence:* a small model needs more steps and checks ([S.3](supplementary-materials.md#s3-limitations-a-small-model-on-a-small-gpu)). During a fallback, message texts leave the machine, so an alert is raised.

**ADR-2: Hybrid search, and the best 5 by rank**

- *Options:* search by meaning only; hybrid with a minimum score; hybrid with a fixed number.
- *Decision:* search by meaning and by keywords, merge the two rankings, let a reranker order the best 10, and give the top 5 to the writer.
- *Why:* on 111 answerable questions the reranker puts the right passage first for 90% and in the top 5 for 96%. Its scores are badly scaled, though: a minimum score of 0.005 kept the right passage for only 85%.
- *Consequence:* the writer also gets weak passages, so it must decide itself whether they answer the question.

**ADR-3: One input agent with tools**

- *Options:* a chain of separate rewrite, split and routing calls; one agent with a few tools.
- *Decision:* one agent gives every part of a message exactly one tool: database, documents, reply, ask back or discard. Code checks that nothing is left over.
- *Why:* real messages mix requests, small talk and follow-ups, and an error in one call of a chain spoils all later calls. In the final run the agent handled 82 of 100 messages correctly.
- *Consequence:* a wrong choice at this step can't be repaired later. If the agent handles nothing, a simple router takes over.

**ADR-4: SQL safety in code and database, not in a model**

- *Options:* rules in the prompt; a classifier that detects dangerous SQL; an allowlist plus database rights.
- *Decision:* three layers: a parsed allowlist (one SELECT, known tables, columns and functions), a role that can only read, and row-level security.
- *Why:* the classifier we tried blocked 118 of 345 correct queries and missed classic attacks such as `OR 1=1`. The database refuses the dangerous ones or keeps them inside the user's own rows.
- *Consequence:* a new table must be added to the allowlist before it can be used.

Two more decisions, on where texts are stored and on the judges, are in [S.2](supplementary-materials.md#s2-further-decisions).

### A.5 ARB and PDPL checklist

| Area | Requirement | State | How |
|---|---|---|---|
| Security | Login and roles | Met | Passwords hashed with Argon2, signed token in an httpOnly cookie, role checked on the server |
| Security | Least privilege | Met | Separate database logins for app, SQL agent, judge and Grafana |
| Security | Encrypted connections | Open | The PoC runs on one machine over HTTP. Production needs TLS and `COOKIE_SECURE=true` |
| Privacy | Only the data that is needed | Met | A customer reads 6 tables and only their own rows. No message texts in service logs, Grafana or Langfuse; they stay in PostgreSQL |
| Privacy | Personal data of others stays hidden | Met | Names, codes and numbers are masked before a question is kept for reuse |
| Privacy | Access, deletion and retention | Open | Users can't view or delete what is remembered, and there is no retention limit yet |
| Residency | Data stays in our region | Partly | Local, with two exceptions: fallback calls send message texts to OpenRouter while our own model is down, and Langfuse, if switched on, gets roles, IDs, scores and times, but no texts |
| Quality | Tested before release | Partly | Test sets, final runs and gates exist. The gates are checked by hand, not automatically |
| Cost | Known and limited | Met | Tokens and cost per message, and limits on calls and time per question |
| Oversight | A person stays in control | Met | An admin reviews each document description; the steps behind an answer can be opened; users rate answers |
| Licences | Allowed to use the data | Met | Origin and licence of every source are in [sources.csv](../poc/src/data/sources.csv) |

---

## B. End-to-End Architecture & C4 Diagrams

### B.1 C1: System context

![C1: system context](diagrams/C1.drawio.png)

**C1: system context** ([image](diagrams/C1.drawio.png), [editable](diagrams/C1.drawio.drawio))

Three kinds of users work with one system. Two external providers are connected: **OpenRouter** (fallback model) and **Langfuse** (optional; gets numbers and IDs, never texts).

### B.2 C2: Service deployment

![C2: service deployment](diagrams/C2.png)

**C2: service deployment** ([image](diagrams/C2.png), [editable](diagrams/C2.drawio))

The diagram shows every service with its port and hardware; the [service table](supplementary-materials.md#s6-services) adds what each one grows with.

- **One service per model.** Ingesting a large PDF must not slow down the chat, and each model has its own demand and cost. In the cloud, the GPU models would share one pool of GPUs and still scale separately.
- **A gateway only where there is a choice.** The LLM Gateway chooses between two providers. Embedding, reranker and guard have no alternative, so callers check their health directly.

### B.3 C3: Offline and online path

![C3: offline path, online path and what happens after the answer](diagrams/C3.png)

**C3: offline path, online path and what happens after the answer** ([image](diagrams/C3.png), [editable](diagrams/C3.drawio))

The file has three main parts, with each workflow in detail beside them.

- **Part A, adding a document (offline).** Check the PDF and all needed services, read its structure, write a description, wait for the admin's review, split, index, verify, go live. The old version keeps working until the new one is ready.
- **Part B, answering a message (online).**

    1. The **guard** stops attacks before anything else runs.
    2. The **input agent** splits the message and gives each part its place, asks back, or refuses.
    3. For each database or document part, a **similar earlier question** is looked up.
    4. The **document agent** and the **SQL agent** answer their parts, one after the other.
    5. The **combiner** writes several answers as one reply. If code finds a number or source lost or added, the answers are shown under separate headings instead.

- **Part C, after the answer.** Feedback, the three judges and monitoring (D.2, D.3).

Both paths use the same embedding service, so documents and questions are always embedded by the same model version.

### B.4 Day-1 over-engineering check

This PoC shows the full design. A first real release would start smaller and add a part only when there is a reason.

| Component | On day 1 | Add it when |
|---|---|---|
| Self-hosted Qwen and GPU | A managed model API, if the data may leave the company | Privacy rules or the monthly bill ask for our own model |
| Separate vector database | `pgvector` in the PostgreSQL we already have | Search in PostgreSQL gets too slow, or lacks a feature we need |
| Separate chat, SQL and ingestion services | One application with clear modules | One part needs to scale or be released alone |
| Reuse of earlier questions | Leave out | Many users repeat the same questions |
| Memory across conversations | Only the current conversation | Users come back to earlier topics |
| Loki, Alloy, MLflow | Log files, and test results in Git | More than one person changes prompts or runs the system |
| Judges | A person reads a sample each week | There are too many answers to read |

**Never left out:** login and roles, read-only database access, row-level security, the guard, checks on numbers and quotes, and a test set.

**Already removed or switched off:** a separate decision model for routing (232 of 271 right, against 259 with Qwen), the SQL classifier (ADR-4), rewriting a question that found nothing (3 more right answers out of 152, but about 6 s slower each time it ran), and a second review call in the SQL agent.

---

## C. Data, Context Engineering & Capacity Sizing

### C.1 Chunking, metadata and model pinning

- **Reading:** headings, paragraphs, lists and tables are kept. Page headers, footers and navigation are dropped. Nothing is written for one particular file.
- **Chunking:** a section that fits stays whole. Longer ones are split at paragraphs, then lines, then sentences, into at most 350 tokens with about 40 overlap. Each chunk is embedded together with its heading path, so "30 days" keeps its context.
- **Two kinds of search:** chunks are searched by meaning; chunks, whole sections and titles by keywords. A heading counts three times, which put the right section first for 93 of 102 section titles, against 83 without it.
- **Metadata:** `document_id`, `version`, `content_hash`, `audience` and `node_type`. The access filter runs inside the vector database, so a passage the user may not read is never fetched.
- **Keeping in step:** an unchanged file is skipped. A changed file becomes a new version that goes live only when all its vectors are stored and counted; then the old vectors are removed. A failed job leaves the old version live.
- **Model pinning:** the guard's revision is fixed; those of the embedding model and reranker are not yet ([to-do 2](supplementary-materials.md#s1-use-cases-and-to-do-list)). Changing the embedding model means indexing every document again.

### C.2 Memory and context

| What | How much | When the model sees it |
|---|---|---|
| Latest turns of this conversation | 3, word for word | Always |
| Facts the user told us (name, team, preferences) | At most 20 per user; a newer fact replaces the old one | Always |
| Older turns of this conversation | Summarised once they pass about 1,000 tokens | When the input agent asks for them |
| Earlier conversations | One summary each; the best match is fetched | When the input agent asks for them |

- **Hybrid compaction:** recent turns stay exact, older ones become short notes of questions with their answers.
- **Only the input agent sees the conversation.** It turns "and its price?" into a complete question, so the SQL and document agents start with a clean, small context.
- **SQL history:** "that order" is resolved before the SQL agent is called. For "last month", both agents take the date of the newest order (28 Oct 2023) as today, because the sample data ends there. It plans on table names only, and gets the columns of just the tables it chose.
- **Company data is looked up again, not remembered.** A saved query may be reused, its old result never. One exception: if a user asks what was said earlier, the answer comes from the saved conversations. Code stops this when the question names a product, supplier or shipper.
- **Memory can't change rights,** and blocked messages are never remembered.
- **How well it works:** the memory test got 29 of 39 checks right. It is weakest on questions in a new conversation: a fact or summary wasn't kept, or the question went to the database instead.

### C.3 Latency budget per step

The budgets are proposals: the P95 of the final runs plus a margin. All values are for the PoC laptop. The judges are not included: they run offline, when nobody is waiting.

| Step | P95, final runs (s) | Budget (s) |
|---|---:|---:|
| Guard | 0.03 | 0.2 |
| Input agent | 7.5 | 10 |
| Similar question: search | 0.16 | 0.3 |
| Similar question: compare | 0.30 | 0.5 |
| Document search and rerank | 0.36 | 0.5 |
| Write the document answer | 9.5 | 12 |
| Verify the document answer | 11.5 | 12 |
| Document agent, whole | 12.6 | 15 |
| SQL agent, one part | 15.8 | 18 |
| Combine | 3.1 alone, 4.7 in whole messages | 6 |
| **Whole answer** | **18.5** | **30** |

*Final runs* (2026-12-23 and 24): 100 questions each for the input agent, document agent, SQL agent and combiner; 40 messages for the other steps and the whole answer, where the input agent took 3.1 s. Combining takes longer in whole messages, because the replies are longer. Some steps ran only a few times in the 40 messages (writing 12, verifying 8, combining 5, comparing 2), so their P95 is the slowest single run. The P95 of the whole answer also depends on a few messages: two of the 40 took longer than 30 s (32.5 s at most).

Almost all the time goes to generating text on the GPU; search and safety checks take well under a second. The user therefore sees each step while waiting. An answer appears only once its checks have finished; what they don't cover is in D.1. A simple SQL question is stopped after 20 s and a broad one after 40 s, with the results so far.

### C.4 Outage fallbacks

| What fails | What happens |
|---|---|
| Qwen, or its graphics card | The gateway switches to Gemini and raises an alert |
| OpenRouter | Nothing changes while Qwen works. There is no fallback until it is back |
| Both models | A clear error; nothing is made up |
| Guard | Everything stops: without it, nobody knows what would get through |
| Embedding, reranker or Qdrant | Document questions fail with a clear message; order questions still work |
| SQL Agent Service | Order questions fail. Document questions still work: the input agent keeps the last list of names it got from this service. Only if the chat service itself restarts during the outage do all messages fail, because it has no list yet ([to-do 1](supplementary-materials.md#s1-use-cases-and-to-do-list)) |
| PostgreSQL | Nobody can sign in or chat, as it holds users, conversations and orders. The user is told: "The database is down at the moment, please try again later". Once it is back, the chat goes on by itself |
| During an upload | The job stops and the previous version stays live |
| Monitoring, MLflow or Langfuse | The assistant works as before |

This is how the code handles each outage. The outages of the SQL Agent Service and of PostgreSQL were tried on a running copy of the service; the others have not been tested from end to end ([to-do 6](supplementary-materials.md#s1-use-cases-and-to-do-list)).

### C.5 CPU, GPU, KV cache and cost

**GPU memory on the PoC (6 GB)**

| Part | Size |
|---|---:|
| Qwen3.5-4B weights, 4-bit | 2.6 GB |
| Context (KV) cache: 8,192 tokens × 32 KiB | 256 MiB |
| Fixed state: 4 slots × 50 MiB | 201 MiB |
| Reranker, working memory and runtime | the rest |
| **In use with both models** | **about 5.3 GB** |

The embedding model and the guard are small, so they run on the CPU, where the guard takes about 20 ms per message.

**How many requests fit?** A SQL call holds up to 2,528 tokens (P95), which is 79 MiB of cache. The shared window of 8,192 tokens fits three of those at once. On a larger GPU, each extra request needs about 130 MiB (cache plus fixed state), so 8 GB of free memory would hold about 60. This is a calculation, not a measurement, and computing speed would be the limit long before memory.

**Growing**

1. *More users at the same time:* a larger GPU with a longer window and parallel requests.
2. *Peaks:* keep one copy of Qwen warm, add copies when requests wait, and let the fallback take the rest.
3. *Many uploads:* more copies of the embedding service; the chat is not affected.

**Cost.** Estimated as if Qwen were hosted, at OpenRouter's price for the closest model: $0.085 per million input tokens and $0.125 per million output tokens. An average SQL question uses 4,688 tokens in and 312 out, and costs about **$0.0004**, or $0.41 per 1,000 questions. Two thirds of the input comes from the prompt cache. An average message in the whole system uses 5,208 tokens in and 327 out over 3.8 LLM calls, and costs about **$0.0005**, or $0.45 per 1,000 messages.

---

## D. Security, Evaluations & Feedback Loop

### D.1 Threat model and safeguards in both directions

| Threat | Safeguards | What remains |
|---|---|---|
| **Prompt injection** in a message | Guard model before any other step; prompts treat messages and documents as data; rights are enforced outside the model | The guard caught 79 of 95 attacks and wrongly blocked 2 of 100 normal messages. What gets through still has only the user's own rights |
| **Reading another customer's data** | Identity from the token; a separate customer check (276 of 288 right); row-level security | If the check is wrong, the database still returns only the customer's own rows |
| **Changing or deleting data** through SQL | Request refused at planning; allowlist; role that can only read | None known |
| **Made-up facts or numbers** | Quotes must exist in the source; numbers must come from a source or result; second check of document answers | An answer that couldn't be confirmed is shown with a note. A statement without numbers in a SQL answer isn't checked ([to-do 10](supplementary-materials.md#s1-use-cases-and-to-do-list)) |
| **Harmful instructions in a document** | Only admins upload; the description is reviewed | No scan of the document text itself |
| **Data leaving the company** | Local model first; alert on fallback; the judges never use the cloud | During a fallback, message texts go to OpenRouter |
| **Stolen or guessed login** | Hashed passwords, token valid for 60 minutes, alert on many failed sign-ins | No lockout and no second factor in the PoC |
| **Overload** | Limits on calls, tokens, rows and time per question | No limit on requests per user yet |

**Input side:** guard → rights from the token → customer check → SQL allowlist → read-only role and row-level security.

**Output side:** quote and number checks → second check of document answers → comparison after combining → no message texts in service logs, Grafana or Langfuse; they stay in PostgreSQL.

### D.2 Offline evaluation and release gates

Each component has its own test set in `poc/evals/`, and the whole system has one of 100 messages. MLflow stores every score with the versions of the prompts, tests, documents and database behind it.

| Component | Final run | Gate |
|---|---:|---:|
| Input agent | **82 of 100** | 82% |
| Document agent | **90 of 100**, alone | 90% |
| SQL agent | **84 of 100**: 69 of 80 normal, 15 of 20 broad | 84% |
| Combiner, with Qwen | **87 of 100** | 87% |
| Whole system, right place | **34 of 40** | 82.5% |
| Whole system, right answer | **25 of 34** | none yet |

**How to read them.** A random draw with a fixed seed picked 100 realistic questions per component and 40 messages for the whole system. The input agent's most common mistake is a message that needs an order *and* a rule: 15 of its 18. For the whole system, place and answer were both right for 30 of 40; with 40 messages, one mistake is 2.5 points. [More on the scores](supplementary-materials.md#s5-how-to-read-the-scores).

**Two judges measure the agents.** After a test run has ended, the SQL judge and the document judge read what it saved: the question, the answer, and the passages, or the tables, queries and results. They give three metrics:

- **Faithful:** RAGAS splits the answer into statements and checks each one against the context. An answer is faithful only if all of them are supported.
- **Relevant:** RAGAS writes the question the answer would fit and compares it with the real one, from 0 to 1.
- **Complete:** is every part of the question answered? Our own yes/no question, with the reasoning written first.

| Judged answers | Faithful | Relevant | Complete | Same verdict as the test |
|---|---:|---:|---:|---:|
| Document agent, 100 | 80.9% of the 68 that state facts | 0.83 | 90.0% | 83 of 100 |
| SQL agent, 93 | 89.5% of the 76 that state facts | 0.88 | 89.2% | 73 of 93 |

**How far to trust them.** On 100 answers with a known verdict, the two judges were right for 95. On real answers they are weaker: the SQL judge caught only 6 of 15 wrong answers. The test score, with known answers, therefore decides about a release, not the judge ([details](supplementary-materials.md#s5-how-to-read-the-scores)).

**Limitation: the judges are biased.** They use the same model that wrote the answers, so they may miss the mistakes that model makes. We accept this for now because of price and capacity: an independent judge needs a second model, our 6 GB GPU is already full (C.5), and a larger GPU or a hosted model costs money. A cloud judge would also send saved conversations out of the company ([to-do 11](supplementary-materials.md#s1-use-cases-and-to-do-list)).

**Release gates.** `evals/scripts/release_gate.py` compares the latest score of each test with its minimum and fails if one is lower, missing, or measured on older prompts or data. The minimums are today's scores, for the whole system one message lower, so a new version may not get worse. The script is run by hand; it is not part of an automatic pipeline yet.

### D.3 Online monitoring, drift and human feedback

**Monitoring.** Prometheus collects the numbers of every service, Loki the log lines and the track of each message, and Grafana shows both with 17 alerts. None of them stores the text of a message or an answer, except that an unexpected crash may quote a value in its error.

**What we collect.** A thumb up or down on each answer, and a good or bad rating when a conversation ends. Both are saved with the answer, its steps, its sources and the versions of the prompts, documents and models that produced it.

**How it is used**

1. **At once:** an answer with a thumbs down is no longer reused for similar questions.
2. **User judge, in batch:** the third judge stands in for the user. It gets only the message and the answer, as the user saw them, writes a rationale and then says good or bad: the thumb it expects. It doesn't see the real thumb.
3. **Compare:** the judge reports how often it agrees with the thumbs, which shows how far it can be trusted. There are no thumbs yet to compare it with. On the final run of the whole system it called 18 of 32 answers good, and agreed with the test on 21 of them. It is too strict, because it doesn't see the conversation.
4. **Fine-tune every week (planned, not built):** a weekly batch job picks 5–10% of the week's answers, with thumbs up and thumbs down but more of the thumbs up, and fine-tunes the user judge on them. It then learns what users like and where answers fail. Once it agrees with the users often enough, its verdicts can raise alerts ([to-do 4](supplementary-materials.md#s1-use-cases-and-to-do-list)).
5. **Watch:** Grafana alerts on more than 5 thumbs down in 24 hours, and on drift: a falling share of thumbs up, questions the tests don't cover, or an input agent that finishes less often.
6. **Improve:** a person reads the bad answers with the judge's rationales and changes the prompt, the code or the documents. The change is tested, and released only if it passes the release gates (D.2).

**Limits.** Step 6 is manual: apart from step 1, nothing changes by itself. The user judge is biased in the same way as the other two (D.2); the comparison with the thumbs is there to show that.

---

## E. Agentic-Ready Extension Hooks

### E.1 Read-only tool contracts

Every tool has a fixed input and output, and its rights are enforced outside the model.

| Tool | Input | Output | Who | Rights enforced by |
|---|---|---|---|---|
| `send_to_database` → `POST /ask` | question; role and customer ID from the token | status, answer, queries, results, charts | Everyone | Customer check, allowlist, read-only role, row-level security |
| `send_to_documents` | question; role from the token | answer with quotes and sources, or "not found" | Everyone | Audience filter in the vector database |
| `fetch_memories` | topic, number of days | one summary, and older turns | Everyone, own conversations only | Filter on user and role |
| `ask_user`, `reply`, `discard` | text | text | Everyone | Code checks: a question that names a product, supplier or shipper can't be answered with `reply` |

The model never fills in the role or the customer ID: the service adds them from the token. A new read-only tool, such as a CRM lookup, needs a contract like these, one line in the agent's prompt, and tests.

### E.2 LLM Gateway

- **One address for every model call:** `POST /v1/chat/completions`, compatible with the OpenAI format, so LangChain and LangGraph work without changes.
- **Provider choice in one place:** health checks every few seconds, immediate failover, and an `X-LLM-Provider` header that says who answered. A caller can also ask for one provider.
- **A new provider** is one entry in the gateway's list. No agent changes.

### E.3 State and human approval

**In place today**

- *State:* LangGraph carries each message through its steps. Conversations, steps and versions are in PostgreSQL.
- *A pause for the user:* when something is missing, the assistant asks back, remembers the open question and continues with the next message.
- *Human review:* a document is only indexed after an admin has checked its description.

**The hook for actions that change data (not built).** Suppose a later version may open a return request:

1. The input agent gets a new tool, `propose_action`. It can only **propose**.
2. The proposal is saved in PostgreSQL as *waiting*, with the action, its values, the reason and who asked.
3. A person with the right role sees exactly what will happen, and approves or rejects it.
4. Only then does a separate write service carry it out, with its own database role and an ID that prevents doing it twice.
5. The result and the approver are logged, and the conversation continues.

The current agents stay read-only. Even a fully manipulated model could then propose something, but never carry it out.

---

## Links

- Working system and how to run it: [poc/README.md](../poc/README.md)
- Design history and measurements: [capstone/README.md](README.md)
- All scores: [metrics.md](metrics.md)
- Demo video: [Google Drive](https://drive.google.com/drive/folders/15kXTCv6z2HyjtaqF1W9R6Gotgml2VVUA?usp=sharing)
