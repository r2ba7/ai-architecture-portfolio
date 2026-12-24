# AI Architecture Portfolio

Work for the course AI Architecture Design (MLOps MENA Academy). The main project is the capstone: **Musa3id**, an operations assistant.

## Musa3id

An assistant that answers policy questions from company documents and looks up orders, read-only. It runs on one laptop, with a self-hosted language model and a cloud model as backup.

- **Answers with proof:** quotes and sources for policies, query results for orders. If there is no answer, it is meant to say so.
- **Everyone sees only their own:** rights come from the login, and the database enforces them.
- **Handles real messages:** several questions at once, follow-ups, incomplete questions and small talk.
- **Watched and tested:** every step is measured, answers are rated and judged, and scores are tied to versions.

![System context](capstone/diagrams/C1.drawio.png)

## Where to find what

| What | Where |
|---|---|
| Architecture document | [PDF](capstone/architecture-document.pdf), [text](capstone/architecture-document.md) |
| Slides | [PDF](capstone/walkthrough-slides.pdf), [PowerPoint](capstone/walkthrough-slides.pptx) |
| Supplementary materials: use cases, to-do list, limitations, what-if | [capstone/supplementary-materials.md](capstone/supplementary-materials.md) |
| Diagrams (C1, C2, C3) | [capstone/diagrams/](capstone/diagrams/) |
| Test results | [capstone/metrics.md](capstone/metrics.md) |
| Design history and measurements | [capstone/README.md](capstone/README.md) |
| Working system: details and setup | [poc/README.md](poc/README.md) |
| Test sets | [poc/evals/](poc/evals/) |
| Demo video | [Google Drive](https://drive.google.com/drive/folders/15kXTCv6z2HyjtaqF1W9R6Gotgml2VVUA?usp=sharing) |

## Run it

You need Windows. An NVIDIA GPU with 6 GB is strongly recommended.

### 1. Set up, once

Install or download:

| What | Where |
|---|---|
| Python 3.12 or newer, with `uv` | [docs.astral.sh/uv](https://docs.astral.sh/uv/) |
| Node.js 20.19 or newer | [nodejs.org](https://nodejs.org) |
| PostgreSQL, running on port 5432 | [postgresql.org](https://www.postgresql.org/download/windows/) |
| llama.cpp, runs the language model | `winget install ggml.llamacpp` |
| The language model, 2.7 GB | [Qwen3.5-4B-Q4_K_M.gguf](https://huggingface.co/unsloth/Qwen3.5-4B-GGUF/blob/main/Qwen3.5-4B-Q4_K_M.gguf) |
| Qdrant 1.20.4, the vector database | [Windows zip](https://github.com/qdrant/qdrant/releases/download/v1.20.4/qdrant-x86_64-pc-windows-msvc.zip); put `qdrant.exe` in `poc/qdrant/bin/` |

Get the code:

```
git clone https://github.com/r2ba7/ai-architecture-portfolio.git
cd ai-architecture-portfolio
```

Create `.env` in the root of the repo:

```
PG_SUPERUSER_PASSWORD=<your PostgreSQL password>
JWT_SECRET=<a long random text>
QWEN_GGUF_PATH=<path of the model file>
```

`OPENROUTER_API_KEY` (the backup model) and the `LANGFUSE_...` keys (traces) are optional, see [poc/README.md, section 4.13](poc/README.md#413-running-it).

Install the packages of the page and create the databases:

```
cd poc/src/frontend
npm install
cd ../..
uv run python scripts/setup_db.py
uv run python scripts/setup_documents_db.py
uv run python scripts/setup_memory_db.py
uv run python scripts/setup_sql_agent_role.py
uv run python scripts/setup_monitoring_db.py
uv run python scripts/install_monitoring.py
```

The setup scripts add the passwords they create to `.env`. The last one downloads Grafana, Prometheus, Loki and Alloy (about 780 MB). Without it, everything else still runs.

Start everything, and leave this terminal open. The first start takes longer, because it downloads the smaller models:

```
uv run python scripts/start_all.py
```

Then load the company documents, once, from `poc/` in a second terminal:

```
uv run python scripts/seed_documents.py
```

### 2. Run the demo cases

With everything started (`uv run python scripts/start_all.py`), from `poc/` in a second terminal:

```
uv run python evals/scripts/demo_cases.py
```

It asks 9 questions as a customer and as an employee: orders, documents, both in one message, follow-ups, charts and one prompt injection. For each it prints the answer, its sources and whether the answer is right. The questions are in [demo_cases.jsonl](poc/evals/questions/demo/demo_cases.jsonl). They are examples, not a score: the measured results are in [capstone/metrics.md](capstone/metrics.md).

### 3. Run the backend

`start_all.py` already starts it. On its own, from `poc/`:

```
uv run poc
```

It answers on http://localhost:8000. To answer questions it also needs the other services, listed with their commands in [poc/README.md, section 4.13](poc/README.md#413-running-it).

### 4. Run the frontend

`start_all.py` already starts it. On its own, from `poc/src/frontend/`:

```
npm run dev
```

Then open http://localhost:5173. The demo accounts are `admin`, `employee`, and one per customer, such as `ALFKI`; the password of all of them is `password`.

### 5. Look behind it

| What | Address | Login |
|---|---|---|
| Grafana: dashboards, alerts and logs (Loki) | http://localhost:3000 | `admin`, with `GRAFANA_ADMIN_PASSWORD` from `.env` |
| MLflow: test results and versions | http://localhost:5000 | none |
| Prometheus: the raw numbers | http://localhost:9090 | none |

## Earlier assignments

| Assignment | Topic | Text | Diagram |
|---|---|---|---|
| 1 | Marketing automation: governance pack | [document](docs/Assignment%201/goverance-pack1.md), [ADRs](adr/Assignment%201/adr-goverance-pack1.md) | [diagram](diagrams/Assignment%201/goverance-pack1.png) |
| 2 | Frequently bought together | [document](docs/Assignment%202/Frequently%20bought%20together.md) | [diagram](diagrams/Assignment%202/Frequently%20bought%20together.drawio.png) |
| 4 | Internal Operations Assistant | [document](docs/Assignment%204/Internal%20Operations%20Assistant%20(with%20Tools).md) | [diagram](diagrams/Assignment%204/Internal%20Operations%20Assistant%20(with%20Tools).png) |
| 5 | Internal Operations Assistant, second version | [document](docs/Assignment%205/Internal%20Operations%20Assistant%20(with%20Tools)%202.md) | [diagram](diagrams/Assignment%205/Internal%20Operations%20Assistant%20(with%20Tools)%202.png) |
