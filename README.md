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
| Demo video | **To be added** |

## Run it

You need Windows, Python 3.12 with `uv`, Node.js, PostgreSQL and llama.cpp. An NVIDIA GPU with 6 GB is strongly recommended. After the one-time setup in [poc/README.md, section 4.13](poc/README.md#413-running-it):

```
cd poc
uv run python scripts/start_all.py
```

Then open http://localhost:5173. The demo accounts are `admin`, `employee`, and one per customer, such as `ALFKI`.

## Earlier assignments

| Assignment | Topic | Text | Diagram |
|---|---|---|---|
| 1 | Marketing automation: governance pack | [document](docs/Assignment%201/goverance-pack1.md), [ADRs](adr/Assignment%201/adr-goverance-pack1.md) | [diagram](diagrams/Assignment%201/goverance-pack1.png) |
| 2 | Frequently bought together | [document](docs/Assignment%202/Frequently%20bought%20together.md) | [diagram](diagrams/Assignment%202/Frequently%20bought%20together.drawio.png) |
| 4 | Internal Operations Assistant | [document](docs/Assignment%204/Internal%20Operations%20Assistant%20(with%20Tools).md) | [diagram](diagrams/Assignment%204/Internal%20Operations%20Assistant%20(with%20Tools).png) |
| 5 | Internal Operations Assistant, second version | [document](docs/Assignment%205/Internal%20Operations%20Assistant%20(with%20Tools)%202.md) | [diagram](diagrams/Assignment%205/Internal%20Operations%20Assistant%20(with%20Tools)%202.png) |
