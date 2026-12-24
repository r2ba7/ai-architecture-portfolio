"""Test reusing the way to the answer of similar earlier questions (chat/similar.py).

    matching   which pairs of questions are taken as similar? Look-alikes may match if they go to
               the same place: the agent still writes its own query. Another place is a failure.
    names      are names, codes and numbers taken out of everything that is stored?
    refresh    does the last list of names stay in use while the SQL agent is down? (offline)
    fill       does code put the new names, numbers and years in the right places of a query, and
               leave it to the model if it can't know?
    rights     who may be helped by whose question, thumbs down
    speed      the same question without and with a similar one known, through the Chat Service: is
               the answer right both times, and how much faster is it?

matching and rights use a collection of their own. speed adds questions to the real one and takes
them out again. Needs all services of the Chat Service running; no one else should use them.
Run:  uv run python evals/scripts/test_similar.py [matching] [names] [refresh] [fill] [rights] [speed]
"""

import argparse
import asyncio
import re
import statistics
import sys
import time
from dataclasses import dataclass
from datetime import date
from uuid import uuid4

import httpx
import sqlglot
from evalset import load
from progress import Progress
from qdrant_client import AsyncQdrantClient
from qdrant_client.models import ScoredPoint

from chat import settings
from chat.clients import ServiceError, Services
from chat.graph import llm_builder
from chat.names import NameList, Names
from chat.prompts import ROUTE_PROMPT
from chat.overview import Overview
from chat.router import Router
from chat.similar import Answered, SectionRef, SimilarQuestions, _match, without_names
from prompt_tracking.catalog import PROMPTS
from prompt_tracking.client import DATABASE, DOCUMENTS, save_test_run
from sql_agent.fill import fill_in
from sql_agent.schemas import ExampleQuery

CHAT_URL = f"http://127.0.0.1:{settings.CHAT_PORT}"
COLLECTION = "answered_questions_test"
QUERY = [ExampleQuery(purpose="q", sql="SELECT count(*) FROM orders")]
STAFF_QUERY = [ExampleQuery(purpose="q", sql="SELECT count(*) FROM employees")]
SECTION = [SectionRef(document_id="d", version=1, node_id=str(uuid4()))]

DATA, MASKING_DATA, SPEED_DATA = load("similar"), load("masking"), load("similar_speed")
# (earlier question, similar new one, where each belongs)
ALL_PAIRS = [(r["earlier"], r["new"], r["place"], r["new_place"]) for r in DATA.rows]
PAIRS = [(a, b, place) for a, b, place, new_place in ALL_PAIRS if place == new_place]
# Look alike, but belong somewhere else: a sure router must overrule the match.
OTHER_PLACE = [p for p in ALL_PAIRS if p[2] != p[3]]


async def matching() -> bool:
    failures: list[str] = []
    found, wrong = 0, 0
    times: list[float] = []
    async with httpx.AsyncClient(timeout=60) as http:
        qdrant, services = AsyncQdrantClient(url=settings.QDRANT_URL), Services(http)
        similar, router = SimilarQuestions(qdrant, services, COLLECTION), Router(
            llm_builder(http), NameList(services), Overview.of(services))
        progress = Progress("Matching", 2 * len(PAIRS) + len(OTHER_PLACE))
        cases = [(a, b, place, place) for a, b, place in PAIRS]
        cases += [(b, a, place, place) for a, b, place in PAIRS]
        for i, (old, new, place, new_place) in enumerate([*cases, *OTHER_PLACE]):
            progress.step(new, wrong)
            await qdrant.delete_collection(COLLECTION)
            await similar.open()
            await similar.remember(uuid4(), 1, "employee", [
                Answered(question=old, place=place, queries=QUERY if place == "orders" else [],
                         sections=SECTION if place == "documents" else [])])
            start = time.perf_counter()
            choice, match = await asyncio.gather(
                router.route(new, "employee"), similar.find(new, "employee"))
            times.append((time.perf_counter() - start) * 1000)
            overruled = match and choice.sure and match.place != choice.place
            if i < len(cases):
                found += bool(match and not overruled)
                if not match or overruled:
                    print(f"      not matched: {old!r} -> {new!r}")
            elif match and not overruled and match.place != new_place:
                wrong += 1
                failures.append(f"   wrong place {match.place} ({match.score:.2f}): {new}")
        await qdrant.delete_collection(COLLECTION)
        await qdrant.close()
    progress.finish(wrong)
    print(f"matching: {found}/{len(cases)} similar questions matched, {len(OTHER_PLACE) - wrong}/"
          f"{len(OTHER_PLACE)} look-alikes kept out of the wrong place; search and router "
          f"together median {statistics.median(times):.0f} ms")
    print("\n".join(failures) or "   no failures")
    right, total = found + len(OTHER_PLACE) - wrong, len(cases) + len(OTHER_PLACE)
    save_test_run("similar-questions", "matching", [ROUTE_PROMPT], {
        "right": right, "total": total, "score": right / total, "matched": found / len(cases),
        "look_alikes_kept_out": 1 - wrong / len(OTHER_PLACE), "median_s": statistics.median(times) / 1000},
        misses=failures, questions=[DATA])
    return not failures


# (question, its query, words that must not be stored, words that must stay)
STORED = [(r["question"], r.get("sql", ""), r.get("gone", []), r.get("stay", [])) for r in MASKING_DATA.rows]


async def refresh() -> bool:
    """While the SQL agent is down, the last list of names stays in use. Offline."""

    class Fake:
        down, calls = True, 0

        async def names_and_today(self) -> tuple[dict[str, list[str]], date]:
            self.calls += 1
            if self.down:
                raise ServiceError("SQL Agent", httpx.ConnectError("down"))
            return {"product": ["Chai"]}, date(2023, 10, 28)

    services, failures = Fake(), []
    listed = NameList(services)

    def check(name: str, ok: bool) -> None:
        if not ok:
            failures.append(f"   {name}")

    try:
        await listed.get()
        check("without any list, an outage is reported", False)
    except ServiceError:
        pass
    services.down = False
    first = await listed.get()
    services.down, listed._until = True, 0.0
    check("the last list stays in use", await listed.get() is first)
    calls = services.calls
    check("not asked again at once", await listed.get() is first and services.calls == calls)
    services.down, listed._until = False, 0.0
    check("a new list once it is back", await listed.get() is not first)
    print(f"refresh: {4 - len(failures)}/4")
    print("\n".join(failures) or "   no failures")
    return not failures


async def names() -> bool:
    failures: list[str] = []
    progress = Progress("Names", len(STORED) + 1)
    async with httpx.AsyncClient(timeout=60) as http:
        known = Names(await Services(http).names())
    for question, sql, gone, stay in STORED:
        progress.step(question, len(failures))
        stored = without_names(Answered(
            question=question, place="orders" if sql else "documents",
            queries=[ExampleQuery(purpose=f"answers: {question}", sql=sql)] if sql else []), known)
        text = stored.model_dump_json().lower() if stored else ""
        print(f"      {stored.question if stored else None}" + (f"\n         {stored.queries[0].sql}" if stored and sql else ""))
        left = [w for w in gone if w in text]
        lost = [w for w in stay if not re.search(w, text)]
        if not stored or left or lost:
            failures.append(f"   {question}: still there {left}, lost {lost}")
    progress.step("alias", len(failures))
    if without_names(Answered(question="q", place="orders", queries=[
            ExampleQuery(sql="SELECT count(*) AS wolza_orders FROM orders")]), known):
        failures.append("   a name in a column alias was stored")
    progress.finish(len(failures))
    print(f"names: {len(STORED) + 1 - len(failures)}/{len(STORED) + 1}")
    print("\n".join(failures) or "   no failures")
    right = len(STORED) + 1 - len(failures)
    save_test_run("similar-questions", "names taken out", [], {
        "right": right, "total": len(STORED) + 1, "score": right / (len(STORED) + 1)}, misses=failures,
        questions=[MASKING_DATA], depends_on=[DATABASE])
    return not failures


COUNT = "SELECT COUNT(*) FROM orders WHERE customer_id = 'WOLZA'"
IN_2016 = "SELECT COUNT(*) FROM orders WHERE order_date >= '2016-01-01' AND order_date < '2017-01-01'"
TOP = "SELECT company_name FROM customers JOIN orders USING (customer_id) GROUP BY 1 ORDER BY COUNT(*) DESC LIMIT 5"
PRICE = "SELECT unit_price FROM products WHERE product_name = 'Chai'"
# (earlier question, its query, new question, the new query or None: the model has to edit it)
FILL: list[tuple[str, str, str, str | None]] = [
    ("How many orders did WOLZA place?", COUNT, "How many orders has ALFKI made?", COUNT.replace("WOLZA", "ALFKI")),
    ("How many orders did WOLZA place?", COUNT, "Number of orders of Wolski Zajazd?", COUNT),
    ("How many orders did Wolski Zajazd place?", COUNT.replace("customer_id = 'WOLZA'",
     "customer_id = (SELECT customer_id FROM customers WHERE company_name ILIKE '%Wolski Zajazd%')"),
     "How many orders did ALFKI place?", COUNT.replace("customer_id = 'WOLZA'",
     "customer_id = (SELECT customer_id FROM customers WHERE company_name ILIKE '%Alfreds Futterkiste%')")),
    ("How many orders did WOLZA place?", COUNT, "How many orders did WOLZA and ALFKI place?", None),
    ("How many orders did WOLZA place?", COUNT, "How many orders were placed?", None),
    ("How many orders did WOLZA place?", COUNT, "How many orders did WOLZA place in 2016?", None),
    ("How many orders did WOLZA place?", COUNT, "How many orders did WOLZA place in March?", None),
    ("How many orders did WOLZA place?", COUNT, "How many orders contained Chai?", None),
    ("How many orders were placed in 2016?", IN_2016, "How many orders did we get in 2019?",
     IN_2016.replace("2017", "2020").replace("2016", "2019")),
    ("How many orders were placed in 2016?", IN_2016.replace("< '2017-01-01'", "<= '2016-12-31'"),
     "How many orders did we get in 2019?",
     IN_2016.replace("2016", "2019").replace("< '2017-01-01'", "<= '2019-12-31'")),
    ("How many orders were placed before 2016?", "SELECT COUNT(*) FROM orders WHERE order_date <= '2015-12-31'",
     "How many orders were placed before 2020?", "SELECT COUNT(*) FROM orders WHERE order_date <= '2019-12-31'"),
    ("How many orders were placed in 2016?", "SELECT COUNT(*) FROM orders WHERE EXTRACT(YEAR FROM order_date) = 2016",
     "How many orders were placed in 2021?", "SELECT COUNT(*) FROM orders WHERE EXTRACT(YEAR FROM order_date) = 2021"),
    ("How many orders were placed this year?", IN_2016, "How many orders did we get this year?", None),
    ("How many orders were placed in March 2016?", IN_2016, "How many orders were placed in April 2016?", None),
    ("Compare the orders of 2016 and 2018",
     "SELECT EXTRACT(YEAR FROM order_date), COUNT(*) FROM orders WHERE EXTRACT(YEAR FROM order_date) IN (2016, 2018) GROUP BY 1",
     "Compare the orders of 2020 and 2021",
     "SELECT EXTRACT(YEAR FROM order_date), COUNT(*) FROM orders WHERE EXTRACT(YEAR FROM order_date) IN (2020, 2021) GROUP BY 1"),
    ("How many orders were placed from 2016 to 2018?",
     "SELECT COUNT(*) FROM orders WHERE order_date >= '2016-01-01' AND order_date < '2019-01-01'",
     "How many orders were placed from 2019 to 2021?", None),
    ("Who are our top 5 customers?", TOP, "Who are our top 10 customers?", TOP.replace("LIMIT 5", "LIMIT 10")),
    ("Who are our top 5 customers?", TOP, "Who are our top customers?", None),
    ("Who are our top five customers?", TOP, "Who are our top ten customers?", None),
    ("Which products cost more than 50?", "SELECT product_name FROM products WHERE unit_price > 50",
     "Which products cost more than 20?", "SELECT product_name FROM products WHERE unit_price > 20"),
    ("What is the price of Chai?", PRICE, "How much is tofu?", PRICE.replace("Chai", "Tofu")),
    ("What is the price of Chai?", PRICE, "How much is the shipping with Speedy Express?", None),
    ("When was order 10248 shipped?", "SELECT shipped_date FROM orders WHERE order_id = 10248",
     "When was order 10300 shipped?", "SELECT shipped_date FROM orders WHERE order_id = 10300"),
    ("When were orders 10248 and 10249 shipped?", "SELECT shipped_date FROM orders WHERE order_id IN (10248, 10249)",
     "When were orders 10300 and 10301 shipped?", None),
    ("Who is Robert King's manager?",
     "SELECT m.last_name FROM employees e JOIN employees m ON m.employee_id = e.reports_to WHERE e.last_name = 'King'",
     "Who is Nancy Davolio's manager?",
     "SELECT m.last_name FROM employees e JOIN employees m ON m.employee_id = e.reports_to WHERE e.last_name = 'Davolio'"),
    ("What is the average order value?", "SELECT AVG(freight) FROM orders", "How much is an order on average?",
     "SELECT AVG(freight) FROM orders"),
]
CODES = {"ALFKI": ("ALFKI", "Alfreds Futterkiste"), "Alfreds Futterkiste": ("ALFKI", "Alfreds Futterkiste"),
         "WOLZA": ("WOLZA", "Wolski Zajazd"), "Wolski Zajazd": ("WOLZA", "Wolski Zajazd")}


async def fill() -> bool:
    failures: list[str] = []
    progress = Progress("Fill in", len(FILL) + 1)
    async with httpx.AsyncClient(timeout=60) as http:
        known = Names(await Services(http).names())

    def filled(old: str, sql: str, new: str, customer: bool = True) -> str | None:
        stored = without_names(Answered(question=old, place="orders", queries=[ExampleQuery(sql=sql)]), known)
        example = _match(ScoredPoint(id="1", version=1, score=1, payload={
            **stored.model_dump(), "by_customer": False}), 1.0, new, known).example
        name = next((n.value for n in example.names if n.kind == "customer"), "")
        queries = fill_in(example, new, CODES.get(name) if customer else None)
        return queries and queries[0].sql

    for old, sql, new, expected in FILL:
        progress.step(new, len(failures))
        got = filled(old, sql, new)
        if got != (expected and sqlglot.parse_one(expected, read="postgres").sql(dialect="postgres")):
            failures.append(f"   {old} -> {new}\n      {got}\n      wanted {expected}")
    progress.step("another customer", len(failures))
    if filled(*FILL[0][:3], customer=False) is not None:
        failures.append("   filled in a customer that the user may not see")
    progress.finish(len(failures))
    print(f"fill: {len(FILL) + 1 - len(failures)}/{len(FILL) + 1}")
    print("\n".join(failures) or "   no failures")
    return not failures


async def rights() -> bool:
    checks: list[tuple[str, bool]] = []
    progress = Progress("Rights", 20)

    def check(name: str, ok: object) -> None:
        progress.step(name, sum(not ok for _, ok in checks))
        checks.append((name, bool(ok)))

    async with httpx.AsyncClient(timeout=60) as http:
        qdrant = AsyncQdrantClient(url=settings.QDRANT_URL)
        similar = SimilarQuestions(qdrant, Services(http), COLLECTION)
        await qdrant.delete_collection(COLLECTION)
        await similar.open()
        mine, staff = uuid4(), uuid4()
        question = "How many orders did I place with Speedy Express?"
        await similar.remember(mine, 1, "customer", [Answered(
            question=question, place="orders", tables=["orders"], queries=[ExampleQuery(
                purpose="orders of WOLZA", sql="SELECT count(*) FROM orders WHERE customer_id = 'WOLZA'")])])
        points, _ = await qdrant.scroll(COLLECTION, with_payload=True)
        check("nothing stored names the customer or the shipper",
              not re.search("wolza|speedy", str(await Services(http).answered("admin", [str(p.id) for p in points])),
                            re.IGNORECASE))
        check("the vector DB holds no text",
              all(set(p.payload) == {"conversation_id", "turn", "usable", "level", "by_customer", "copy_of"} for p in points))
        check("a customer's question helps a customer", await similar.find(question, "customer"))
        employee = await similar.find(question, "employee")
        check("and an employee, who is told a customer asked it", employee and employee.example.by_customer)

        salary = "How much revenue did each employee bring in?"
        await similar.remember(staff, 1, "employee", [
            Answered(question=salary, place="orders", tables=["employees"], queries=STAFF_QUERY)])
        points, _ = await qdrant.scroll(COLLECTION, with_payload=True)
        ids = [str(p.id) for p in points]
        customer, employee = [await Services(http).answered(role, ids) for role in ("customer", "employee")]
        check("PostgreSQL gives a customer only the texts for everyone, staff all of them",
              set(customer) == {str(p.id) for p in points if p.payload["level"] == "all"}
              and set(employee) == set(ids) and len(customer) < len(employee))
        check("an employee's question helps an admin", await similar.find(salary, "admin"))
        check("but never a customer, because customers can't read the table employees",
              await similar.find(salary, "customer") is None)
        shared, price = uuid4(), "Which products cost more than 50?"
        await similar.remember(shared, 1, "admin", [Answered(
            question=price, place="orders", queries=[ExampleQuery(
                purpose="prices", sql="SELECT product_name FROM products WHERE unit_price > 50")])])
        check("a staff query on tables that customers may read helps a customer",
              await similar.find(price, "customer"))
        await similar.forget(shared)
        joined = "Which supplier delivers the most products?"
        await similar.remember(shared, 1, "admin", [Answered(
            question=joined, place="orders", tables=["products"], queries=[ExampleQuery(
                purpose="q", sql="SELECT company_name FROM products JOIN suppliers USING (supplier_id)")])])
        check("but not if one of its tables is for staff, whatever the caller says",
              await similar.find(joined, "customer") is None)
        await similar.forget(shared)
        policy = "How many days do I have to return an item?"
        await similar.remember(shared, 1, "admin", [Answered(
            question=policy, place="documents", sections=SECTION)])
        check("and a staff question about documents never helps a customer",
              await similar.find(policy, "customer") is None)
        await similar.forget(shared)

        await similar.set_usable(staff, 1, False)
        check("after a thumbs down it is out", await similar.find(salary, "admin") is None)
        await similar.set_usable(staff, 2, True)
        check("another turn's thumbs up changes nothing", await similar.find(salary, "admin") is None)
        await similar.set_usable(staff, 1, True)
        check("after a thumbs up it is back", await similar.find(salary, "admin"))
        await similar.remember(staff, 1, "employee", [
            Answered(question=salary, place="orders", tables=["employees"], queries=STAFF_QUERY)])
        check("sending a turn twice stores it once", (await qdrant.count(COLLECTION)).count == 2)
        await similar.forget(staff)
        check("a forgotten conversation is out", await similar.find(salary, "admin") is None)

        # An answer that was given again, and then rated down
        first, again, rule = uuid4(), uuid4(), "May I use my own phone at work?"
        document = Answered(question=rule, place="documents", sections=SECTION, answer="Yes [1].")
        await similar.remember(first, 1, "employee", [document])
        found = await similar.find(rule, "employee")
        check("a document answer is kept", found and found.answer == "Yes [1]." and found.identical)
        await similar.remember(again, 1, "employee", [document.model_copy(update={"copy_of": found.id})])
        check("the same answer given again isn't matched itself", (await similar.find(rule, "employee")).id == found.id)
        await similar.set_usable(again, 1, False)
        check("a thumbs down on it takes out the first one too", await similar.find(rule, "employee") is None)
        await similar.remember(first, 1, "employee", [document.model_copy(
            update={"question": "May I use my own phone at work after 3 months?"})])
        found = await similar.find("May I use my own phone at work after 9 months?", "employee")
        check("with a number in the question, its answer isn't kept", found and not found.answer)
        for conversation in (first, again):
            await similar.forget(conversation)

        unknown = SimilarQuestions(qdrant, Services(httpx.AsyncClient(transport=httpx.MockTransport(
            lambda _: httpx.Response(503)))), COLLECTION)
        try:
            await unknown.remember(staff, 1, "employee", [Answered(question=salary, place="orders", queries=QUERY)])
            stored = True
        except ServiceError:
            stored = False
        check("without the list of names nothing is stored", not stored)
        check("and nothing is matched", await unknown.find(question, "admin") is None)
        await similar.forget(mine)
        await qdrant.delete_collection(COLLECTION)
        check("without the collection there is no match and no error", await similar.find(salary, "admin") is None)
        await qdrant.close()
    failures = [name for name, ok in checks if not ok]
    progress.finish(len(failures))
    print(f"rights: {len(checks) - len(failures)}/{len(checks)}")
    print("\n".join(f"   FAILED: {f}" for f in failures) or "   no failures")
    return not failures


@dataclass
class Case:
    first: str
    second: str
    has: str  # regex the answer of the second must contain
    roles: tuple[tuple[str, str | None], tuple[str, str | None]] = (("employee", None), ("employee", None))


CUSTOMERS = (("customer", "ALFKI"), ("customer", "WOLZA"))
CASES = [Case(r["first"], r["second"], r["has"], tuple(tuple(who) for who in r["roles"])) for r in SPEED_DATA.rows]


async def speed(match: str = "") -> bool:
    cases = [c for c in CASES if match.lower() in f"{c.first} {c.second}".lower()]
    failures: list[str] = []
    rows: list[tuple[float, float, str]] = []
    progress = Progress("Speed", 3 * len(cases))

    async with httpx.AsyncClient(base_url=CHAT_URL, timeout=400) as http:
        async def ask(question: str, who: tuple[str, str | None]) -> tuple[dict, float]:
            progress.step(question, len(failures))
            start = time.perf_counter()
            r = await http.post("/chat", json={"username": "test-chat", "message": question, "role": who[0], "customer_id": who[1]})
            r.raise_for_status()
            return r.json(), time.perf_counter() - start

        for case in cases:
            conversation = uuid4()
            first, _ = await ask(case.first, case.roles[0])
            before, seconds_before = await ask(case.second, case.roles[1])
            (await http.put(f"/answered/{conversation}/1", json={
                "role": case.roles[0][0], "learned": first["learned"]})).raise_for_status()
            try:
                after, seconds_after = await ask(case.second, case.roles[1])
            finally:
                (await http.delete(f"/answered/{conversation}")).raise_for_status()
            shortcut = after["parts"][0]["shortcut"] if after["parts"] else None
            rows.append((seconds_before, seconds_after, str(shortcut)))
            calls = [sum(bool(s["llm"]) for s in x["trace"]["steps"]) for x in (before, after)]
            print(f"      {seconds_before:5.1f} s -> {seconds_after:5.1f} s  LLM calls {calls[0]} -> {calls[1]}"
                  f"  {shortcut}  {case.second}\n         before: {before['reply'][:260]!r}\n"
                  f"         after:  {after['reply'][:700]!r}")
            if not first["learned"]:
                failures.append(f"   nothing learned from: {case.first} ({first['outcome']})")
            elif shortcut != "used":
                failures.append(f"   shortcut {shortcut}: {case.second}")
            if after["outcome"] != "answered" or not re.search(case.has, after["reply"]):
                failures.append(f"   wrong answer [{after['outcome']}]: {case.second}\n      -> {after['reply'][:300]!r}")
            leaked = case.roles == CUSTOMERS and "ALFKI" in str(after)
            if leaked:
                failures.append(f"   another customer's code is in the result: {case.second}")
    progress.finish(len(failures))
    used = [(b, a) for b, a, shortcut in rows if shortcut == "used"]
    if not match:  # a few chosen questions are no score
        wrong = len({f.splitlines()[0].split(": ", 1)[1].split(" (")[0] for f in failures})
        save_test_run("similar-questions", "speed", [p for p in PROMPTS if p.id.startswith(("chat.", "sql."))], {
            "right": len(cases) - wrong, "total": len(cases), "score": 1 - wrong / len(cases),
            "shortcut_used": len(used) / len(cases),
            "median_s_without": statistics.median(b for b, _, _ in rows),
            "median_s_with": statistics.median(a for _, a, _ in rows)},
            misses=failures, questions=[SPEED_DATA], depends_on=[DOCUMENTS, DATABASE])
    print(f"speed: shortcut used {len(used)}/{len(cases)}")
    if used:
        print(f"   median {statistics.median(b for b, _ in used):.1f} s without, "
              f"{statistics.median(a for _, a in used):.1f} s with")
    print("\n".join(failures) or "   no failures")
    return not failures


async def main() -> bool:
    sys.stdout.reconfigure(encoding="utf-8")
    groups = {"matching": matching, "names": names, "refresh": refresh, "fill": fill, "rights": rights, "speed": speed}
    parser = argparse.ArgumentParser(description="Test reusing similar questions")
    parser.add_argument("groups", nargs="*", metavar="group", help=f"{', '.join(groups)} (default: all)")
    parser.add_argument("--match", default="", help="only speed questions containing this text")
    args = parser.parse_args()
    groups["speed"] = lambda: speed(args.match)
    chosen = args.groups or list(groups)
    if unknown := set(chosen) - set(groups):
        parser.error(f"unknown group: {', '.join(unknown)}")
    return all([await groups[name]() for name in groups if name in chosen])


if __name__ == "__main__":
    sys.exit(0 if asyncio.run(main()) else 1)
