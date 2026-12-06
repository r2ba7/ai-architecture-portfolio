# Internal Operations Assistant (with Tools)

See the [Internal Operations Assistant Architecture Diagram](../../diagrams/Assignment%205/Internal%20Operations%20Assistant%20(with%20Tools)%202.png).

### 2
#### 2.1 Security

- **Ingestion Security:** Apply file validation, malware scanning, content inspection, PII detection, and chunk/metadata validation before indexing documents.
- **PDPL / PII Protection:** Collaborate with Data Engineering to perform upstream PII masking or redaction before documents enter the RAG pipeline. Hash identifiers where appropriate, with runtime validation as an additional safeguard.
- **Access Control:** Validate employee identity at the Backend Service and enforce role-based authorization and document-level permissions during retrieval. Customer/order tools must independently authorize database access.
- **Data Residency:** Deploy application services, databases, Object Storage, and approved AI infrastructure within the required hosting region.

#### 2.2 Performance

- **Service Separation:** Separate Ingestion, Query (RAG), and Embedding Services to isolate background document processing from latency-sensitive queries, allowing each workload to scale independently. The Shared Embedding Service serves both ingestion and query workloads.
- **GPU Resource Management:** Budget GPU VRAM for static model weights, dynamic per-query KV-Cache growth (affected by context length and concurrency), and runtime overhead. Retrieved RAG chunks increase context length and therefore KV-Cache requirements.

#### 2.3 Availability

- **Vector DB Failure:** Return a token-free, rule-based fallback for RAG queries while keeping non-RAG customer/order operations available. Queue or retry pending ingestion indexing after recovery.
- **LLM Provider Failure:** Use background health checks, alerts, and the LLM Gateway to fail over between providers (e.g., Groq to Qwen). If all providers are unavailable, return a controlled response for LLM-dependent operations.

#### 2.4 Evolution

- **Service Reusability:** Expose the Shared Embedding Service through a common interface so future AI applications can reuse embedding capabilities.
- **Provider Independence:** Use the LLM Gateway to abstract provider-specific integrations, allowing providers to be replaced or added without rewriting core business logic.

## 3. Multi-Turn Context Engineering

- **Chat History Strategy:** Adopt a Hybrid approach with token-budget monitoring. Retain recent messages verbatim and compact older messages into summaries when context usage approaches a configurable threshold. Preserve important entities, IDs, attributes, decisions, and constraints. Optionally retrieve relevant summaries from previous conversations as long-term memory.
- **Query Rewriting & Conflict Handling:** The Query Support Service retrieves relevant history, resolves references, and synthesizes standalone queries instead of embedding raw transcripts. Compound requests are decomposed into independent subqueries for classification and routing. Newer explicit instructions take precedence; ambiguous conflicts trigger clarification. Cross-Encoder reranking improves the relevance of retrieved documents.

## Optional Bonus — Day-1 vs. Scale-Up Check

To avoid over-engineering, I would intentionally defer the following components:

1. **Dedicated Vector Database:** If the existing enterprise database supports vector embeddings, similarity search, and the required indexing capabilities, I would leverage it rather than introduce another database. A dedicated Vector DB can be introduced later if performance, scalability, or retrieval requirements exceed the existing database's capabilities.

2. **Full Multi-Adapter LLM Gateway:** I would initially rely on managed cloud LLM APIs directly, provided they satisfy enterprise security, compliance, and governance requirements. A dedicated gateway would introduce unnecessary complexity at this stage. It can be introduced when multiple model providers require centralized routing, fallback mechanisms, cost management, observability, or unified governance.

**Principle:** Start with existing enterprise infrastructure and managed cloud services wherever possible. Introduce additional components only when measurable business, technical, or operational requirements justify their complexity.
