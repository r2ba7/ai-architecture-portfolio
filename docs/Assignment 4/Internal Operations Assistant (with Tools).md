# Internal Operations Assistant (with Tools)

See the [Internal Operations Assistant Architecture Diagram](../../diagrams/Assignment%204/Internal%20Operations%20Assistant%20(with%20Tools).png)

## 1. Offline Ingestion Flow

The offline ingestion pipeline processes internal policies and operational manuals in digital PDF/DOCX formats. Documents are parsed and their original versions are retained in object storage. The extracted content is cleaned, divided into meaningful chunks, and enriched with metadata such as document ID, version, page number, department, and access permissions. The processed chunks are then stored in object storage, while their embeddings and associated references and metadata are indexed in the vector database. This approach separates document storage from semantic indexing, allowing the original documents and processed chunks to remain accessible while enabling efficient semantic retrieval.

## 2. Online Inference Flow

Employees interact with the assistant through an input channel. Requests first pass through an initial input safeguard before reaching the backend, where queries are decomposed and classified by intent into policy inquiries, customer/order lookups, or fallback requests. Policy inquiries follow the RAG pipeline: query validation and access checks are performed before embedding and vector retrieval. The vector database returns the Top-K matching chunk references, which are used to retrieve the actual chunk content from object storage. Retrieved content is then checked for relevance, authorization. Customer/order inquiries follow a separate structured-data path. Relevant entities and parameters are extracted and validated, and authorization is enforced before approved database tools access customer and order records. The retrieved data is then passed to the LLM for response generation. Unrelated requests are directed to a controlled fallback path rather than unnecessarily invoking document retrieval. Finally, generated responses pass through an output safeguard to help prevent sensitive-data leakage and inappropriate disclosures before being returned to the employee. The design combines semantic retrieval for unstructured knowledge with controlled tools for transactional data access, keeping the two data domains separate while providing a unified employee experience.

### 3. Architectural Trade-Off Decisions

#### 3.1 Parsing, Chunking & Sync Strategy

- **Chunking:** Fixed-window chunking is simple but may split related content. Semantic chunking adds processing complexity. **Selected: Parent-child hierarchical chunking**, preserving document structure and enabling top-down retrieval with small overlaps between leaf chunks.
- **Synchronization:** Overwriting documents is simpler but loses history. **Selected: Versioning**, using stable `document_id`, `chunk_id`, `parent_id`, `document_version`, and `content_hash` to track updates and deletions.
- **Hard formats:** OCR and web crawling are excluded from the MVP to avoid unnecessary processing and infrastructure complexity.

#### 3.2 Embedding Compute & Retrieval Design

- **Compute:** Single CPU is inexpensive but slower; GPU offers higher throughput at greater cost. **Selected: Multi-worker CPU parallelism** for a balance between throughput and cost.
- **Model consistency:** Use the same embedding model, version, dimensionality, and preprocessing for ingestion and query embedding. Model changes require re-embedding existing documents.
- **Retrieval:** Fixed Top-K is simple but inflexible. **Selected: Dynamic Top-K with cross-encoder reranking**, calibrated using ground-truth evaluation metrics such as Recall@K and refined through user feedback.

#### 3.3 Cost Control & AI Harness (Guardrails)

- **Cost control:** **Selected: Intent-based routing** to short-circuit small talk and unsupported requests, avoiding unnecessary Vector DB and LLM calls.
- **Prompt injection:** Prompt-only rules are insufficient. Use layered input and retrieved-context safeguards, optionally supported by a lightweight classifier.
- **Tool security & PDPL:** Enforce server-side authorization, RBAC, approved tool access, and parameterized queries. Apply data minimization and output inspection to prevent unauthorized PII disclosure.

### 4. Feasibility & Over-Engineering Check
- **MVP Scope:** Start with a modular monolith, keeping the policy RAG pipeline and customer/order tools as separate logical modules. This avoids the operational overhead of microservices while the system has only two primary routing paths. Extract components into independent services when workload, scaling, or deployment requirements diverge.
- **Stakeholder Pushback:** A stakeholder may require sub-second responses for all requests. However, complex RAG and database queries involve multiple processing stages. Instead, define realistic latency targets based on request complexity and optimize each processing path independently.

### 5. Admin Guardrail Config (Optional)
1. Maintain a professional, concise, and helpful tone.
2. Answer policy questions using approved internal documents only; otherwise respond, "I don't know based on the available documentation."
3. Do not answer unrelated or prohibited topics.
4. Access customer/order data only through approved tools and after authorization.
5. Never disclose unauthorized personal or sensitive information.