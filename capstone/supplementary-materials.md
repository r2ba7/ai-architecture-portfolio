# Musa3id: Supplementary Materials

Details that go beyond the [architecture document](architecture-document.md). References such as C.4 or D.2 point to its sections.

## S.1 Use cases and to-do list

| # | Who | Use case | What happens |
|---|---|---|---|
| 1 | Everyone | Ask about a policy | The document agent answers with quotes and sources, only from documents the role may read |
| 2 | Everyone | Ask about orders | The SQL agent reads the database; a customer sees only their own rows |
| 3 | Everyone | Ask for figures over time or a ranking | The same, with a chart when the result fits one |
| 4 | Everyone | Ask several things in one message | The input agent splits it, each part goes to its agent, one combined reply |
| 5 | Everyone | Ask a follow-up, or about an earlier conversation | The latest 3 turns are always known; older ones are fetched when needed |
| 6 | Everyone | Ask an incomplete question | The assistant asks back, and the next message completes it |
| 7 | Everyone | Ask something that was answered before | A saved document answer is reused, or the saved query runs again on current data |
| 8 | Everyone | Small talk, or say something about themselves | Short reply; facts about the user are remembered |
| 9 | Everyone | Ask for something that isn't there | Meant to reply "not in the documents" or "not in the data"; not fully enforced yet (to-do 10) |
| 10 | Everyone | Ask for a change, or for another customer's data | Refused |
| 11 | Everyone | Try to manipulate the assistant | The guard blocks the message before any other step |
| 12 | Everyone | Rate an answer or a conversation | Thumbs up or down, good or bad (D.3) |
| 13 | Everyone | See how an answer was made | Every step, query and check. One setting, `IS_HIDDEN`, hides them |
| 14 | Admin | Add, replace or delete a document | Upload, review the description, index, go live; the old version works until then |
| 15 | Operator | Watch the system | Dashboard, track of each message, alerts |
| 16 | Operator | Judge a test run, or saved answers | Batch jobs (D.2, D.3) |
| 17 | Operator | Check a new version before release | Test sets, scores tied to versions, release gates |

**To do.** None of this is done yet.

| # | To do | State today |
|---|---|---|
| 1 | A separate service for the names in the database, used by both the input agent and the SQL agent | The input agent gets them from the SQL Agent Service and keeps the last list while that is down (C.4) |
| 2 | Pin the versions of the embedding and reranker models | Only the guard's is pinned |
| 3 | Fine-tune models on real feedback, first of all the user judge on the thumbs | There are no thumbs yet |
| 4 | Run the user judge every week and fine-tune it (D.3), and raise alerts from its verdicts | It is started by hand, without fine-tuning or alerts |
| 5 | Improve memory across conversations | 29 of 39 checks right |
| 6 | Test uploads through the web page, outages and long conversations from end to end | Built, but not tested that way |
| 7 | Run the release gates automatically | Started by hand |
| 8 | Encrypted connections; let users view and delete what is remembered; a retention limit | Not built (A.5) |
| 9 | Actions that change data, with human approval | Not built, on purpose. E.3 describes the hook |
| 10 | No statement without a source | In the final run, the SQL agent told a customer that an account can't be used on two devices, only because the database holds no device information. Code checks its numbers and dates, not its other statements. What the input agent replies itself isn't checked for facts either |
| 11 | A judge that is independent of the model it judges | All three judges use the model that wrote the answers, because of price and GPU capacity (D.2) |
| 12 | Host the models in a data centre or cloud that meets our data rules, as a real project would | They run on one laptop (S.3, S.4) |

## S.2 Further decisions

**ADR-5: Document text in object storage, not in the vector database**

- *Options:* store text and vectors together; keep them apart.
- *Decision:* for documents, Qdrant holds only vectors, IDs and access labels. Their text is in object storage, by document and version. Conversation summaries and earlier questions work the same way: Qdrant has their vectors and IDs, PostgreSQL their text.
- *Why:* each text is in one place, behind that place's access rules, and document versions can be traced. All vectors can be rebuilt from the texts.
- *Consequence:* one extra read per search, and the two must stay in step, which the ingestion job checks.

**ADR-6: Three judges, all batch jobs**

- *Options:* judge each answer before it is sent; judge saved answers later.
- *Decision:* later, in batches, with the same local model. One judge measures the SQL agent, one the document agent, and one stands in for the user (D.2, D.3).
- *Why:* judging takes about 9 s per document answer and 15 s per SQL answer, on the GPU the users are waiting for. A cloud judge would send saved conversations out of the company.
- *Consequence:* quality problems are seen afterwards, not at once, and the model judges its own work.

## S.3 Limitations: a small model on a small GPU

Some parts of this system have more steps than the task itself needs. We know this, and it is a trade-off: everything runs on one mid-range consumer GPU, so we add steps in order to use less of it at a time.

**What limits us**

- **GPU:** one RTX 3060 MaxQ Laptop GPU with 6 GB. The language model and the reranker already take about 5.3 GB, so the embedding and guard models run on the CPU, and the parts of a message run one after the other.
- **Model:** Qwen3.5-4B, compressed to 4 bits. It loses track when one call asks for several things. Its reasoning mode helps, but one answer took 52 seconds with it, so it is on only for repairing a failed query.
- **Context window:** 8,192 tokens, shared by all requests running at once. A whole document, a long conversation or the full database schema doesn't fit.

**What we added because of it**

| Limit | Extra step | With a stronger model or GPU |
|---|---|---|
| Weak model | One small task per call. Example: asking "is this only about the customer's own data?" in a call of its own is right in 96% of cases, against 82% inside the planning call | Fewer, larger calls |
| Weak model | Code checks quotes, numbers and queries, and a second call verifies document answers | Code checks stay; the second call may go |
| Weak model | After combining several answers, code compares numbers and sources, and falls back to separate headings. Qwen got 44 of 50 right, Gemini 50; we keep Qwen so that answers stay local | The check stays, but rarely steps in |
| Small context | The SQL agent plans on table names first, then sees only the columns of the tables it needs | One call with the whole schema |
| Small context | Only the best 5 passages reach the writer; older turns are summarised and fetched on demand | More passages and turns, fewer steps |
| Little GPU time | Answers and queries of earlier, identical questions are reused | Still saves cost, no longer needed for speed |

**What it costs us:** more parts to maintain and test, and a slower answer, because every step waits for the same GPU.

**What is not a workaround:** the guard, the login-based rights, read-only database access and row-level security. They would stay with any model.

## S.4 What if: a stronger model and GPU

This section is a plan. Nothing in it is built or measured, and it depends on no particular model.

With a stronger model on a strong GPU, **one agent with all the tools** would replace the input agent, the document agent, the SQL agent and the combiner:

guard → **one agent** → code checks → answer

| Tool | What it does |
|---|---|
| `search_documents` | Embedding, search and reranking; returns the best passages the user may read |
| `run_sql` | Runs one read-only query, with the user's own rights |
| `fetch_memories` | Finds older turns and earlier conversations |

- **How it works:** the agent sees the conversation and the whole database schema. It calls the tools it needs, several at the same time, and writes one answer. It answers a greeting, asks back or refuses by itself, so it needs no separate tools for that.
- **What goes:** routing, splitting, planning in a separate call, the second check of document answers, and combining.
- **What stays:** the guard, rights from the login token, read-only access, row-level security, the code checks on numbers and quotes, the test sets and the release gates.
- **Room to grow:** a stronger model can choose between more tools, so a new data source becomes a new tool instead of a new agent.

| Question | Today: median / slowest (s) | Model calls today | Calls with one agent | Target, P95 (s) |
|---|---:|---:|---:|---:|
| Simple: a greeting, or asking back | 2.1 / 3.4 | 1–2 | 1 | 3 |
| Normal: orders or policies | 7.1 / 18.5 | 2–9 | 2 | 10 |
| Very complex: orders and policies in one message | 18.5 / 32.5 | 7–8 | 2–4 | 20 |

No answer should take longer than 30 s. The targets are proposals to agree on with the users. Today's times are from the final run (12 simple, 21 normal and 5 very complex messages).

**What we would have to solve**

- **Privacy:** the model runs in a data centre or cloud that meets our data rules, with a contract on where data is kept and that it isn't used for training.
- **Outages:** the fallback is a second provider that meets the same rules. Without one, the user sees that the assistant is down.
- **Testing:** with one agent it is harder to see which part made a mistake, so every tool call is still logged and tested alone.

**Alternative: two agents.** One talks to the user: it clarifies the question and fetches memories. The other has all the tools for the data sources. This separates the tasks more clearly, but adds at least one call to each data question. We would start with one agent, and split it only if the tests show that it mixes up the two tasks.

## S.5 How to read the scores

The final run used a fixed set of 100 questions per component, taken from larger test sets, and 40 messages for the whole system. All runs used the same prompts, settings and data; those of the input agent and the whole system were repeated after the last code changes. Only realistic questions could be drawn, so no question was picked because the assistant is known to get it right. Before the draw we left out security attacks, repeated questions and cases whose right answer is open to discussion.

- **Input agent:** 15 of its 18 mistakes were messages that need an order *and* a rule, such as "Can I still return order 15905?".
- **SQL agent:** its unseen questions were written outside this project, but we used the mistakes of an earlier run to improve the agent, so they are no longer fully unseen. Repeating a run without any change moves the score by a few points, so a difference that small between two versions proves nothing.
- **Whole system:** 6 of the 40 messages have no answer to compare, such as small talk; one of them went wrong: a harmless message was blocked. A separate AI agent checked the expected answers against the documents and the database. We then corrected 15 of the 34. Both the place and the answer were right for 30 of 40. With 40 messages, one mistake is 2.5 points.

**How far to trust them.** On 100 answers with a known verdict, written for this test, the two judges were right for 95: they let none of the 59 wrong ones pass and failed 5 of the 41 right ones. On the agent's real answers the document judge is stricter: it caught 8 of the 10 wrong answers, but also failed 15 of the 90 right ones. One doubted statement is enough to fail an answer: for "16 weeks is 112 days" it said that the document doesn't give the number of days. Its score also moves by a few points when the same answers are judged again. The SQL judge caught only 6 of the 15 wrong answers it could judge: when a query itself is wrong, the answer still fits its result, and the judge has no other source. It also failed 11 of 78 right answers, mostly refusals. For 7 answers with long lists its form didn't fit in the output limit. The test score, with known answers, therefore decides about a release, not the judge. Every statement is saved with its verdict and reason.

**The user judge** (D.3) is too strict: it doesn't see the conversation, so a short answer to a follow-up looks unclear to it, and an honest "not in the documents" often counts as bad.

## S.6 Services

| Service | Port | Runs on | Grows with |
|---|---|---|---|
| Frontend (React) | 5173 | CPU | Users |
| Backend Service: login, rights, conversations | 8000 | CPU | Requests |
| Chat Service: input agent, document agent, combiner | 8005 | CPU | Messages |
| SQL Agent Service | 8008 | CPU | Order questions |
| Ingestion Service | 8004 | CPU | Uploads |
| LLM Gateway | 8003 | CPU | LLM calls |
| Self-hosted Qwen (llama.cpp) | 8080 | **GPU** | Waiting requests, GPU load |
| Reranker Service | 8002 | **GPU** | Document questions |
| Embedding Service | 8001 | CPU | Uploads and questions |
| Guard Service | 8006 | CPU | Messages |
| Vector DB (Qdrant), PostgreSQL, Object Storage | 6333, 5432, folder | CPU | Data |
| Prompt Tracking and MLflow | 8010, 5000 | CPU | Test runs |
| Prometheus, Loki, Alloy, Grafana | 9090, 3100, 12345, 3000 | CPU | Services watched |
