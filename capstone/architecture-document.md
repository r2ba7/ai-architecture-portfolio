# Operations Assistant — Architecture Document (OUTLINE)

> Outline only: headings, what each part will say, and where the facts come from. No body text yet.
> Target: 6–8 pages as PDF. Page budget per section in brackets.
> Domain: **Internal Operations Assistant** — policy Q&A over company PDFs + read-only order lookups (Northwind). Actors: Admin, Employee, Customer.

---

## A. Framing, Governance & ADRs  [~1.25 pages]

### A.1 Problem and business goals
- Pain points: staff and customers ask the same policy and order questions; answers must be grounded, private and cheap.
- Goals (3–4), e.g. G1 trustworthy grounded answers, G2 data privacy per role, G3 low running cost (local-first), G4 self-service for customers.
- Scope in / out (in: policy Q&A, read-only order lookups, multi-turn memory; out: any write action, OCR, web crawling, refunds as actions).
- Source: capstone/README.md §1, poc/README.md §1.

### A.2 Ranked NFRs
- Table: rank, NFR, target, how it is measured.
- Candidate order: 1 Security/privacy (no cross-customer leak), 2 Faithfulness, 3 Availability (fallbacks), 4 Latency, 5 Cost, 6 Evolvability.

### A.3 Architecture principles (3–5)
- Identity from the login token, never from the prompt.
- Local-first, fallback second.
- Fixed workflow in code, LLM fills the steps (document agent, SQL agent mandatory steps).
- Every model is its own service with a health check.
- Every decision binary; every score tied to a version (MLflow).
- Each principle linked to a goal.

### A.4 ADRs (3+; short: context, options, decision, consequence)
- ADR-1 Self-hosted Qwen + gateway fallback vs API-only.
- ADR-2 Hybrid search (dense + BM25 all levels, RRF, cross-encoder, top 5 by rank) vs dense only / score threshold.
- ADR-3 Qwen one-letter router vs OpenDecider-nano (259 vs 232 / 271) → later replaced by the input agent.
- ADR-4 Input agent with tools vs one-step call (48/50 holdout).
- ADR-5 Read-only SQL in four layers vs prompt rules only.
- ADR-6 Text in object storage, vectors + IDs only in Qdrant.
- (Pick 3–5 to fit the page.)

### A.5 ARB / PDPL compliance checklist
- Checklist table: item, how it is met, evidence (file/test).
- Security, privacy/PDPL (data minimisation, RLS, no texts in Langfuse/Loki, masking in saved similar questions), residency (local; fallback leaves the machine and alerts), evals, cost, human oversight (admin reviews document description, thumbs, staff see SQL work), licences (sources.csv).

---

## B. End-to-End Architecture & C4 Diagrams  [~1.5 pages]

### B.1 C1 System Context
- Diagram: capstone/diagrams/C1 (exists). Actors, the Operations Assistant, LLM providers.

### B.2 C2 Service Deployment
- Diagram: capstone/diagrams/C2 (exists; check it matches the current services).
- Table of services: name, port, device, scaling signal (Frontend, Backend, Chat, SQL Agent, Ingestion, LLM Gateway, Qwen, Embedding, Reranker, Guard, Prompt Tracking/MLflow, Qdrant, PostgreSQL, object storage, Prometheus/Loki/Alloy/Grafana; Decision Service + Gateway marked off).
- Two-gateway rule, shared GPU pool with one service per model.

### B.3 C3 Dual-Path
- Offline ingestion: health gate → upload/preview → parse → normalize → chunk → index → versions → verify.
- Online inference: guard → input agent (tools: memory, SQL agent, document agent, reply, ask back, discard) → agents → combine (Gemini on OpenRouter; headings if a number or source changes) → save, track, judge later.
- Diagram: ingestion-flow.drawio exists; online path diagram missing → to draw.

### B.4 Day-1 over-engineering check
- What a Day-1 version would drop or defer, with the trigger to add it (e.g. Decision Gateway already off; MLflow/Grafana optional; separate reranker service).
- Source: Assignment 5 bonus, now applied to this system.

---

## C. Data, Context Engineering & Capacity Sizing  [~1.75 pages]

### C.1 Chunking, metadata sync, model pinning
- Heading-aware parsing, 350/40 BGE-token recursive chunks, embedded text ≤ 512 with heading path, parents stored not embedded, BM25 on all levels (heading ×3: 93 vs 83 of 102).
- Versioning: document_id, version, content_hash, superseded, force re-ingest; verify_ingestion coverage check.
- Pinned model revisions; one embedding model for ingest and query; `*_MODEL_ID` settings.

### C.2 Multi-turn memory and SQL history
- Latest 3 turns always in context; past ~1,000 tokens the older turns are compacted into a summary (questions + answers only).
- fetch_memories tool: past conversation summaries by embedding top 20 → reranker → age decay → top 1, plus this conversation's older turns.
- Facts table memory.user_facts (max 20 per user, same/different → latest wins), all facts given to the input agent every turn.
- Identity and rights never changed by memory (login token only).
- SQL: plan → schema in a fresh context → query → review in a fresh context; similar-question reuse of masked SQL.

### C.3 Hop-by-hop P95 latency budget
- Table per hop: guard, input agent, search, rerank, writer, verify, SQL agent parts, combine, save.
- Have: medians (input agent ~1.9 s, document path ~10 s, SQL ~21 s). **P95 per hop not measured yet** → from logs.steps.

### C.4 Outage fallbacks
- Table: component down → behaviour (Qwen → Gemini via gateway + alert; guard down → nothing passes; embedding/reranker/Qdrant down → documents unavailable, orders still work; lost GPU detection; PostgreSQL down; monitoring down → app still works).

### C.5 CPU/GPU/KV-cache and cost sizing
- Hardware: one RTX 3060 Max-Q, 6 GB VRAM. Qwen Q4_K_M 8k + reranker ≈ 5.3 GB; embedding and guard on CPU.
- KV cache per token × context × concurrency → how many requests fit on this GPU; prompt cache on for chat, off for ingestion.
- Cost per message (Langfuse estimate as if hosted).

---

## D. Security, Evaluations & Feedback Loop  [~1.75 pages]

### D.1 Threat model and safeguards in both directions
- Threats table (prompt injection, cross-customer data, SQL write/exfiltration, hallucinated numbers, data leaving the machine, admin upload abuse).
- Input side: guard model (chunked, ≥ 0.5 blocks; 79/95 caught, 2/100 wrongly blocked), customer scope check (276/288), SQL allowlist (sqlglot) + read-only role + RLS (no SQL guard model: it blocked correct queries and missed tautologies).
- Output side: quote check, number check, verify call, SQL review, no texts in telemetry.

### D.2 Offline evals and release gates
- Golden sets in evals/*.jsonl, versioned in MLflow with prompt and data versions.
- Results table: retrieval (MRR@10 0.93, top-1 90%, top-5 96%), document chats 134/152, SQL 65/66 + 384 checks, input agent 48/50 holdout, memory 92/101, judge 100/105.
- LLM-as-a-judge: rationale then three yes/no; unbiased by not seeing thumbs, scoring evidence, tested on known verdicts. Note: same Qwen judges itself — state the bias and how it is limited.
- Release gates: proposed thresholds per suite (to decide).

### D.3 Online monitoring, drift and human feedback
- Prometheus / Loki / Grafana roles, stage track per message, 12 alerts.
- Feedback: thumbs per answer, conversation rating, end-of-day judge, cause analysis on fail / thumbs down.
- Drift: what signals (thumbs-down rate, judge pass rate, router/agent unfinished counts, not-found rate) and what triggers a re-eval.

---

## E. Agentic-Ready Extension Hooks  [~0.75 page]

### E.1 Read-only tool contracts with RBAC
- Input agent tools and SQL agent as contracts: input, output, allowed roles, enforcement layer.

### E.2 LLM Gateway abstraction
- OpenAI-compatible `/v1/chat/completions`, provider health, `X-LLM-Provider`, adding a provider = config.

### E.3 State and HITL approval hooks
- LangGraph state, conversation tables, ask-back as a built-in pause; where an approval step would sit for future write tools (not built).

---

## Appendix (outside the page limit, if allowed)
- Links: repo paths, diagrams, eval files, demo video.
