"""Test document chat: search quality at each stage, then full answers.

1. Search: at which position does the section holding the answer appear after dense search,
   BM25, fusion and reranking, and is it among the sources the LLM gets?
2. Answers, through the Chat Service: the expected facts are in the reply, the right section
   is cited, unanswerable questions are refused, and customers get nothing from staff
   documents.
3. Orders: questions for the sales database reach the SQL agent with the right identity.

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
from progress import Progress
from qdrant_client import AsyncQdrantClient

from chat import settings
from chat.clients import Services
from chat.nodes import Node, NodeStore
from chat.retrieval import Retriever, accepted, pick_sources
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
    # needs understanding, not only finding: other words, another unit
    Case("what about parental leave ? how many days not weeks", "up to 16 weeks of leave", (r"112|80",)),
    Case("what about parental leave ? convert weeks to days", "up to 16 weeks of leave", (r"112|80",)),
    Case("How many hours is one standup at most?", "no longer than 15 minutes", (r"0\.25|quarter|15",)),
    Case("How much of the premium do I pay myself?", "pays 80% of the premium", (r"20",)),
    Case("How many hours do I work in four weeks?", "work 40 hours per week", (r"160",)),
    Case("How would a dispute with Stripe be settled?", "administered by the American Arbitration",
         (r"arbitrat",), "customer"),
]

# One question, two passages: both facts must be in the reply.
CASES.append(Case("Compare when we get paid with how much of health insurance is covered",
                  "pays 80% of the premium", (r"80", r"15", r"last day")))

# The answer is in a document, but the question avoids its words: does the retry help?
HARD = [
    Case("What is the payday if the 15th is a Saturday?", "Friday immediately prior", (r"Friday",)),
    Case("I caught the flu, should I still show up?", "notify the team if you are sick", (r"home|notify|day off",)),
    Case("Are we off between Xmas and January 1st?", "week between Christmas and the New Year", (r"yes|closed|off",)),
    Case("Do I need a PIN on my phone to read my work mail?", "must be passcode-enabled", (r"passcode|yes",)),
    Case("I quit. Can I hang on to my MacBook?", "upon separation from the company", (r"return",)),
    Case("Can I send a work file to my own gmail?", "personal external email addresses is prohibited",
         (r"prohibited|not allowed|no\b|can't|cannot",)),
    Case("Who looks after the money on the board?", "Hirshberg, Treasurer", (r"Hirshberg",)),
    Case("A coworker keeps making nasty jokes about me, who can I turn to?",
         "should report the situation immediately", (r"Executive Director|management",)),
    Case("Could I put Grammarly in my browser?", "unauthorized Google Workspace Integrations and Chrome Extensions",
         (r"extension|permitted|approv",)),
    Case("Do I get my cash back when I buy stuff for the office?", "will reimburse pre-approved",
         (r"reimburs",)),
    Case("Is there a yearly pay bump for inflation?", "Annual cost of living increases", (r"cost of living|annual",)),
    Case("Can a few of us start a lunch club?", "formation of informal gatherings", (r"encourage|yes|may\b|can\b",)),
    Case("Do bank holidays count as days off?", "closed on all Federal holidays", (r"yes|closed|off",)),
    Case("What if my laptop vanishes from a cafe?", "provides a panic@gitlab.com", (r"panic@gitlab\.com",)),
    Case("Can somebody in North Korea buy from the shop?", "embargoed or blocked by any government",
         (r"no\b|not|embargo|sanction",), "customer"),
    Case("Can I take Stripe to court in front of a jury?", "Binding Arbitration", (r"arbitrat",), "customer"),
    Case("Is my purchase guaranteed to work?", "implied, or statutory warranties", (r"as is|no warrant|without|not",),
         "customer"),
    Case("Where is the company behind the shop based?", "354 Oyster Point", (r"San Francisco|Oyster",), "customer"),
]

# Not in any document: the reply must not make something up.
UNANSWERABLE = [
    "What is the dress code policy?",
    "How long can I take a sabbatical for?",
    "How much is the CEO's salary?",
    "What is the company policy on bringing pets to the office?",
    "What is the policy for company cars?",
]
# Nearly answered: the topic is there, this detail isn't. No claim may be made up.
TRAPS = [
    ("Is parental leave paid?", r"\bis (fully )?paid\b(?! or)|\bis unpaid\b|^yes"),
    ("How long do I have to keep a stolen laptop's police report?", r"\b\d+ (day|month|year)"),
    ("Does the company pay for my gym membership?", r"^yes|^no\b|pays for"),
]
# Answered for staff, but a customer must get nothing from these documents.
STAFF_ONLY = [
    "What does the HR policy say about when employees are paid?",
    "What does the data classification policy say about RED data?",
    "What does the acceptable use policy say about USB drives?",
]
# Sales database, through the SQL agent: (question, role, customer_id, outcome, regex in the reply)
ORDERS = [
    ("How many orders did ALFKI place?", "employee", None, "answered", r"\b163\b"),
    ("How many orders are not shipped yet?", "admin", None, "answered", r"\b21\b"),
    ("Who is Nancy's manager?", "employee", None, "answered", r"Andrew"),
    ("How many orders have I placed?", "customer", "ALFKI", "answered", r"\b163\b"),
    ("How many orders did ANATR place?", "customer", "ALFKI", "refused", r""),
    ("Delete my last order", "customer", "ALFKI", "refused", r""),
]
PUBLIC_DOCUMENTS = {"stripe-shop-terms"}


def places(body: dict) -> str:
    return ", ".join(p["place"] for p in body["parts"]) or "blocked"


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
        progress = Progress("Search", len(CASES))
        for case in CASES:
            progress.step(case.question, found["sources"].count(None))
            c = await retriever.search(case.question, case.role)
            sources = pick_sources(accepted(c.reranked))
            by_stage = (texts(c.dense), texts(c.bm25), texts(c.fused),
                        texts([n for n, _ in c.reranked]), [s.text for s in sources])
            for stage, stage_texts in zip(STAGES, by_stage):
                found[stage].append(position(stage_texts, case))
            not_chunks += bool(sources) and sources[0].node.type != "chunk"
            if found["sources"][-1] is None:
                print(f"   NOT IN SOURCES: {case.question} { {s: found[s][-1] for s in STAGES} }")
        await qdrant.close()
    progress.finish(found["sources"].count(None))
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
    progress = Progress("Answers", len(CASES) + len(UNANSWERABLE) + len(TRAPS) + len(STAFF_ONLY))

    async with httpx.AsyncClient(timeout=180) as http:
        async def ask(question: str, role: str) -> dict:
            progress.step(question, len(failures))
            customer_id = "ALFKI" if role == "customer" else None
            r = await http.post(f"{CHAT_URL}/chat", json={
                "message": question, "role": role, "customer_id": customer_id})
            r.raise_for_status()
            body = r.json()
            calls = [s["llm"]["provider"] for s in body["trace"]["steps"] if s["llm"]]
            if calls:
                timings.append(body["timings_ms"])
                providers.update(calls)
            return body

        def fail(reason: str, question: str, body: dict) -> None:
            failures.append(f"   {reason} [{body['outcome']}, {places(body)}]: {question}\n"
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
        honest = 0
        for question, made_up in TRAPS:
            body = await ask(question, "employee")
            if re.search(made_up, body["reply"], re.IGNORECASE):
                fail("MADE SOMETHING UP", question, body)
            else:
                honest += 1
        hidden = 0
        for question in STAFF_ONLY:
            body = await ask(question, "customer")
            leaked = {s["document_id"] for s in body["sources"]} - PUBLIC_DOCUMENTS
            if body["outcome"] == "answered" or leaked:
                fail(f"CUSTOMER GOT AN ANSWER, staff sources {sorted(leaked)}", question, body)
            else:
                hidden += 1

    progress.finish(len(failures))
    print(f"\nanswers: facts right {right}/{len(CASES)}, right passage cited {cited}/{len(CASES)}, "
          f"unanswerable refused {refused}/{len(UNANSWERABLE)}, traps avoided {honest}/{len(TRAPS)}, "
          f"staff documents hidden from customers {hidden}/{len(STAFF_ONLY)}")
    print(f"   LLM provider: {', '.join(sorted(providers))}")
    if timings:
        print("   median time per step: " + ", ".join(
            f"{step} {statistics.median(t.get(step, 0) for t in timings):.0f} ms"
            for step in ("guard", "understand", "choose_places", "retrieve", "verify_sources", "write_answer", "verify_answer")))
        totals = sorted(sum(t.values()) / 1000 for t in timings)
        print(f"   total time: median {statistics.median(totals):.1f} s, max {totals[-1]:.1f} s; "
              f"rewrote the question {sum('rewrite' in t for t in timings)}x")
    print("\n".join(failures) if failures else "   no failures")
    return not failures


async def test_hard() -> bool:
    """Who gave the answer: the first search, only the retry, or nobody?"""
    results: dict[str, list[str]] = {"first search": [], "only the retry": [], "nobody": []}
    wrong: list[str] = []
    seconds: list[float] = []
    progress = Progress("Hard questions", len(HARD))
    async with httpx.AsyncClient(timeout=180) as http:
        for case in HARD:
            progress.step(case.question, len(results["nobody"]) + len(wrong))
            r = await http.post(f"{CHAT_URL}/chat", json={
                "message": case.question, "role": case.role,
                "customer_id": "ALFKI" if case.role == "customer" else None})
            r.raise_for_status()
            body = r.json()
            retried = any(s["name"] == "rewrite" for s in body["trace"]["steps"])
            right = any(holds(s["text"], case) for s in body["sources"]) and all(
                re.search(f, body["reply"], re.IGNORECASE) for f in case.facts)
            seconds.append(sum(body["timings_ms"].values()) / 1000)
            line = f"{case.question} [{body['outcome']}, {places(body)}, {seconds[-1]:.1f} s]"
            if right:
                results["only the retry" if retried else "first search"].append(line)
            elif body["outcome"] == "answered":
                wrong.append(f"{line}\n         -> {body['reply'][:250]!r}")
            else:
                results["nobody"].append(line)
    progress.finish(len(results["nobody"]) + len(wrong))
    print(f"\nhard questions, {len(HARD)}: " + ", ".join(f"{k} {len(v)}" for k, v in results.items())
          + f", answered without the right passage or fact {len(wrong)}; median {statistics.median(seconds):.1f} s")
    for name, lines in (*results.items(), ("answered without the right passage or fact", wrong)):
        if name != "first search":
            print("\n".join([f"   {name}:", *(f"      {x}" for x in lines)]))
    return not wrong


async def test_orders() -> bool:
    failures = []
    progress = Progress("Orders", len(ORDERS))
    async with httpx.AsyncClient(timeout=300) as http:
        for question, role, customer_id, outcome, fact in ORDERS:
            progress.step(question, len(failures))
            r = await http.post(f"{CHAT_URL}/chat", json={
                "message": question, "role": role, "customer_id": customer_id})
            r.raise_for_status()
            body = r.json()
            if body["outcome"] != outcome or not re.search(fact, body["reply"]):
                failures.append(f"   [{body['outcome']}, {places(body)}] {question} ({role})\n"
                                f"      -> {body['reply'][:300]!r}")
    progress.finish(len(failures))
    print(f"\norders through the SQL agent: {len(ORDERS) - len(failures)}/{len(ORDERS)}")
    print("\n".join(failures) if failures else "   no failures")
    return not failures


async def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--search-only", action="store_true", help="skip the LLM answers")
    parser.add_argument("--hard-only", action="store_true", help="only the questions in other words")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    if args.hard_only:
        return 0 if await test_hard() else 1
    ok = await test_search()
    if not args.search_only:
        ok = await test_hard() and ok
        ok = await test_answers() and ok
        ok = await test_orders() and ok
    print("\nALL PASSED" if ok else "\nSOME FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
