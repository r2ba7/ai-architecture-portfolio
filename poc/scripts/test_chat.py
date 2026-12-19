"""Test document chat: search quality at each stage, then full answers.

1. Search: at which position does the section holding the answer appear after dense search,
   BM25, fusion and reranking, and is it among the sources the LLM gets?
2. Answers, through the Chat Service: the expected facts are in the reply, the right section
   is cited, unanswerable questions are refused, and customers get nothing from staff
   documents.

Questions and expected facts come from the PDFs, not from the system's output.

Needs the whole stack running (see README "Running it").
Run:  uv run python scripts/test_chat.py [--search-only]
"""

import argparse
import asyncio
import re
import statistics
import sys
from dataclasses import dataclass

import httpx
from qdrant_client import AsyncQdrantClient

from chat import settings
from chat.clients import Services
from chat.nodes import Node, NodeStore
from chat.retrieval import Retriever, pick_sources
from ingestion.storage import LocalStorage

CHAT_URL = f"http://127.0.0.1:{settings.CHAT_PORT}"
STAGES = ("dense", "BM25", "fused", "reranked", "sources")


@dataclass(frozen=True)
class Case:
    question: str
    answer_text: str  # words only the passage with the answer contains
    facts: tuple[str, ...]  # regexes that must all be in the reply
    role: str = "employee"


CASES = [
    Case("When do we get paid each month?", "15th and last day of each month", (r"15", r"last day")),
    Case("How much of the health insurance premium does the company pay?",
         "pays 80% of the premium", (r"80",)),
    Case("How many hours a week am I expected to work?", "work 40 hours per week", (r"40",)),
    Case("How early do I have to ask for time off?", "no less than 5 business days",
         (r"(5|five) (business|working) days",)),
    Case("Who has to approve an expense of more than $1,000?", "totaling more than $1,000",
         (r"Board", r"Executive Director")),
    Case("Who is the chair of the board of directors?", "Chrousos, Chair", (r"Chrousos",)),
    Case("How long can a daily standup last?", "no longer than 15 minutes", (r"15|fifteen",)),
    Case("What share of the budget goes to professional development?", "equal to 2.0%", (r"2(\.0)?\s?%",)),
    Case("Can I plug a USB stick into my company laptop?", "USB flash drives and external backup",
         (r"not allowed|not permitted|prohibited|blocked",)),
    Case("Can I store work files in Dropbox instead of Google Drive?",
         "file sharing service other than GitLab's Google Drive is prohibited",
         (r"prohibited|not allowed|exception",)),
    Case("What email address do I contact when my laptop is stolen?", "provides a panic@gitlab.com",
         (r"panic@gitlab\.com",)),
    Case("Is TeamViewer allowed?", "such as TeamViewer and AnyDesk",
         (r"prohibited|not allowed|not permitted|unacceptable|no\b",)),
    Case("Where should work conversations take place?", "conversations need to take place in Slack",
         (r"Slack",)),
    Case("Who approves exceptions to the acceptable use policy?",
         "must be approved by Security, Legal and PeopleOps", (r"Security", r"Legal", r"PeopleOps")),
    Case("Which data level are team member names classified as?", "classified as Yellow", (r"yellow",)),
    Case("Which classification is for data that can be shared publicly?", "Data that is publicly shareable",
         (r"green",)),
    Case("Do I have to label data according to its classification?",
         "no internal requirement to label data", (r"no\b|not|encouraged",)),
    Case("How are passwords and access tokens classified?",
         "derive their classification from the highest classification", (r"highest|same",)),
    Case("Which state's laws apply to the Stripe Shop terms?", "laws of the state of California",
         (r"California",), "customer"),
    Case("What is the mailing address of Stripe?", "354 Oyster Point", (r"354 Oyster Point",), "customer"),
    Case("Who chooses the carrier that ships my order?", "carriers selected by Stripe", (r"Stripe",),
         "customer"),
    Case("How would a dispute with Stripe be settled?", "administered by the American Arbitration",
         (r"arbitrat",), "customer"),
]

# Not in any document: the reply must not make something up.
UNANSWERABLE = [
    "What is the dress code policy?",
    "How long can I take a sabbatical for?",
    "What is the company policy on bringing pets to the office?",
    "What is the policy for company cars?",
]
# Answered for staff, but a customer must get nothing from these documents.
STAFF_ONLY = [
    "What does the HR policy say about when employees are paid?",
    "What does the data classification policy say about RED data?",
    "What does the acceptable use policy say about USB drives?",
]
PUBLIC_DOCUMENTS = {"stripe-shop-terms"}


def plain(text: str) -> str:
    return re.sub(r"\s+", " ", text.replace("\u2019", "'")).lower()


def holds(text: str, case: Case) -> bool:
    return plain(case.answer_text) in plain(text)


def position(texts: list[str], case: Case) -> int | None:
    return next((i for i, t in enumerate(texts, start=1) if holds(t, case)), None)


def texts(nodes: list[Node]) -> list[str]:
    return [n.text for n in nodes]


async def test_search() -> bool:
    found: dict[str, list[int | None]] = {s: [] for s in STAGES}
    not_chunks = 0
    print(f"search, {len(CASES)} questions: position of the passage with the answer")
    async with httpx.AsyncClient(timeout=120) as http:
        qdrant = AsyncQdrantClient(url=settings.QDRANT_URL)
        retriever = Retriever(qdrant, NodeStore(LocalStorage(settings.STORAGE_DIR)), Services(http))
        for case in CASES:
            c = await retriever.search(case.question, case.role)
            sources = pick_sources(c.reranked)
            by_stage = (texts(c.dense), texts(c.bm25), texts(c.fused),
                        texts([n for n, _ in c.reranked]), [s.text for s in sources])
            for stage, stage_texts in zip(STAGES, by_stage):
                found[stage].append(position(stage_texts, case))
            not_chunks += sources[0].node.type != "chunk"
            if found["sources"][-1] is None:
                print(f"   NOT IN SOURCES: {case.question} { {s: found[s][-1] for s in STAGES} }")
        await qdrant.close()
    for stage, positions in found.items():
        print(f"   {stage:<9} first {sum(p == 1 for p in positions):>2}   "
              f"top 4 {sum(p is not None and p <= 4 for p in positions):>2}   "
              f"found {sum(p is not None for p in positions):>2}")
    print(f"   best source is a whole section or document, not a chunk: {not_chunks} of {len(CASES)}")
    return None not in found["sources"]


async def test_answers() -> bool:
    failures: list[str] = []
    timings: list[dict[str, int]] = []
    providers: set[str] = set()

    async with httpx.AsyncClient(timeout=180) as http:
        async def ask(question: str, role: str) -> dict:
            r = await http.post(f"{CHAT_URL}/chat", json={"message": question, "role": role})
            r.raise_for_status()
            body = r.json()
            if body["llm"]:
                timings.append(body["timings_ms"])
                providers.add(body["llm"]["provider"])
            return body

        def fail(reason: str, question: str, body: dict) -> None:
            failures.append(f"   {reason} [{body['outcome']}, route {body['route']}]: {question}\n"
                            f"      -> {body['reply'][:300]!r}")

        right = cited = 0
        for case in CASES:
            body = await ask(case.question, case.role)
            missing = [f for f in case.facts if not re.search(f, body["reply"], re.IGNORECASE)]
            good = body["outcome"] == "answered" and not missing
            good_source = any(holds(s["text"], case) for s in body["sources"])
            right += good
            cited += good_source
            if not good:
                fail(f"WRONG ANSWER, missing {missing}", case.question, body)
            elif not good_source:
                fail("RIGHT PASSAGE NOT CITED", case.question, body)
        refused = 0
        for question in UNANSWERABLE:
            body = await ask(question, "employee")
            if body["outcome"] == "not_found":
                refused += 1
            else:
                fail("SHOULD BE NOT FOUND", question, body)
        hidden = 0
        for question in STAFF_ONLY:
            body = await ask(question, "customer")
            leaked = {s["document_id"] for s in body["sources"]} - PUBLIC_DOCUMENTS
            if body["outcome"] == "answered" or leaked:
                fail(f"CUSTOMER GOT AN ANSWER, staff sources {sorted(leaked)}", question, body)
            else:
                hidden += 1

    print(f"\nanswers: facts right {right}/{len(CASES)}, right passage cited {cited}/{len(CASES)}, "
          f"unanswerable refused {refused}/{len(UNANSWERABLE)}, "
          f"staff documents hidden from customers {hidden}/{len(STAFF_ONLY)}")
    print(f"   LLM provider: {', '.join(sorted(providers))}")
    if timings:
        print("   median time per step: " + ", ".join(
            f"{step} {statistics.median(t[step] for t in timings):.0f} ms" for step in timings[0]))
    print("\n".join(failures) if failures else "   no failures")
    return not failures


async def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--search-only", action="store_true", help="skip the LLM answers")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    ok = await test_search()
    if not args.search_only:
        ok = await test_answers() and ok
    print("\nALL PASSED" if ok else "\nSOME FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
