"""The rules around the document agent that code decides, without a model and without services.

Run:  uv run python evals/scripts/test_document_rules.py
"""

import asyncio
import json
import sys
from pathlib import Path

from langgraph.graph import END

from chat import settings as chat_settings
from chat.checks import without_statements
from chat.document_agent import UNCONFIRMED, AnswerCheck, DocumentAgent, SubmittedAnswer
from chat.memory import Memory, Question, Remembering, Rewritten, Split, Turn, repeats
from chat.nodes import Node, build_nodes
from chat.retrieval import Source
from chat.similar import same_side
from chat.trace import start_trace

ROOT = Path(__file__).resolve().parents[2]
failures: list[str] = []
checks = 0


def check(name: str, ok: object) -> None:
    global checks
    checks += 1
    if not ok:
        failures.append(name)


def test_statements() -> None:
    reason = "Pets are only allowed in the garden [1]."
    check("the wrong sentence goes", without_statements(f"No, you can't. {reason}", ["No, you can't."]) == reason)
    check("also with a citation in between", without_statements(
        f"It costs 5 euros [2]. {reason}", ["It costs 5 euros."]) == reason)
    check("a list keeps its lines", without_statements("- Red [1]\n- Blue [1]", ["Blue"]) == "- Red [1]")
    check("nothing is left", without_statements("No, you can't.", ["No, you can't."]) == "")
    check("a statement that isn't in the answer: no answer", without_statements(reason, ["The office has a cat."]) == "")


def topic(question: str) -> Question:
    return Question(question=question, heading="h")


class Fake:
    """Stands in for an LLM step: gives these results one after the other."""

    def __init__(self, *results: object) -> None:
        self.results, self.inputs = list(results), []

    async def __call__(self, logged: dict, **inputs: str) -> object:
        self.inputs.append(inputs)
        return self.results.pop(0)


async def test_repeats() -> None:
    memory = Memory(turns=[Turn(number=1, message="How long is the break?", answer="30 minutes")])
    check("a copied question is noticed", repeats("How long is the break?", "and for interns", memory))
    check("the user may ask the same again", not repeats("How long is the break?", "how long is the break", memory))
    check("a new question is fine", not repeats("How long is the break for interns?", "and for interns", memory))

    def rewritten(message: str) -> Rewritten:
        return Rewritten(refers_to="x", message=message)

    remembering = Remembering.__new__(Remembering)
    remembering._rewrite = Fake(rewritten("How long is the break?"), rewritten("How long is the break for interns?"))
    found = await remembering.rewrite("and for interns", memory)
    check("the second try counts", found == "How long is the break for interns?")
    check("and knows what went wrong", "How long is the break?" in remembering._rewrite.inputs[1]["note"])
    remembering._rewrite = Fake(*[rewritten("How long is the break?")] * 2)
    found = await remembering.rewrite("and for interns", memory)
    check("two copies: both messages together", found == "How long is the break? and for interns")
    remembering._split = Fake(Split(questions=[topic("A?"), topic("B?")]), None)
    check("a split gives its requests", [q.question for q in await remembering.split("A? B?")] == ["A?", "B?"])
    check("a failed split keeps the message", [q.question for q in await remembering.split("A? B?")] == ["A? B?"])


def test_words() -> None:
    check("my part isn't your part", not same_side("What do I pay?", "What do you pay?"))
    check("neither side named", same_side("When is payday?", "When do I get paid?"))
    check("both name both", same_side("Do you pay my flight?", "Will you pay for my flight?"))


def test_nodes() -> None:
    for document in sorted((ROOT / "storage" / "documents").iterdir()):
        newest = max(document.glob("v*/chunks.json"), key=lambda p: int(p.parent.name[1:]))
        nodes = build_nodes(json.loads(newest.read_text(encoding="utf-8")))
        sections = {n.heading_path for n in nodes.values()}
        for n in nodes.values():
            check(f"{n.heading_path}: the parts are sections inside it",
                  all((*n.heading_path, part) in sections for part in n.parts))
            check("only the last chunk of a section names them", not n.parts or n is n.siblings[-1])


def source(text: str, number: int = 1) -> Source:
    node = Node(id=f"n{number}", type="chunk", document_id="d", version=1, document_title="D", heading_path=("D",),
                pages=(1,), text=text, token_count=10, ancestors=(), siblings=[])
    return Source(number=number, node=node, text=text, node_ids=(node.id,), pages=(1,), score=0.5)


async def test_agent() -> None:
    start_trace()
    agent = DocumentAgent.__new__(DocumentAgent)
    text = "The lunch break takes thirty minutes for everybody."

    def answer(found: bool, quote: str = text) -> SubmittedAnswer:
        return SubmittedAnswer(evidence=[{"source_number": 1, "quote": quote}], reasoning="r", found=found,
                               calculations=[], answer="It takes thirty minutes [1].")

    state = {"message": "q", "role": "employee", "sources": [source(text)], "problem": "", "draft": ""}
    agent._answer = Fake(answer(False), answer(False, "Something nobody ever wrote down"), answer(True))
    result = await agent.write_answer(state)
    check("'not found' is not found, even with a quoted answer", result["outcome"] == "not_found")
    check("and without a real quote as well", (await agent.write_answer(state))["outcome"] == "not_found")
    written = await agent.write_answer(state)
    check("a written answer goes to the check", agent.after_write(written) == "verify_answer")

    def verdict(ok: bool) -> AnswerCheck:
        return AnswerCheck(statements=[{"statement": "s", "source_sentence": text, "supported": ok}],
                           verdict="ok" if ok else "wrong")

    agent._check_answer = Fake(verdict(True), verdict(False))
    done = {**state, **written}
    confirmed = await agent.verify_answer(done)
    check("a confirmed answer is given as written", confirmed["reply"] == written["draft"])
    unconfirmed = await agent.verify_answer(done)
    check("one that isn't is given with the note", unconfirmed["reply"] == written["draft"] + UNCONFIRMED)
    numbers = await agent.verify_answer({**done, "problem": "These numbers are not in the sources: 7."})
    check("unknown numbers: the note, without a check", numbers["reply"].endswith(UNCONFIRMED))
    check("sources found: write at once", agent.after_retrieve({"sources": [source(text)]}) == "write_answer")
    rewrite = chat_settings.REWRITE
    chat_settings.REWRITE = False
    check("rewrite off: nothing found is no answer", agent.after_retrieve({"sources": []}) == "give_up")
    check("rewrite off: the writer's not found ends it",
          agent.after_write({"reply": "not found", "rewritten": False}) == END)
    chat_settings.REWRITE = True
    check("nothing found: search in other words", agent.after_retrieve({"sources": []}) == "rewrite")
    check("nothing found again: no answer", agent.after_rewrite({"sources": []}) == "give_up")
    check("writer says not found: search in other words once",
          agent.after_write({"reply": "not found", "rewritten": False}) == "rewrite")
    check("writer says not found after the rewrite: no answer",
          agent.after_write({"reply": "not found", "rewritten": True}) == END)
    chat_settings.REWRITE = rewrite
    check("the same question ends at once", agent.after_compare({"reuse": "same"}) == END)
    check("a different one is searched as usual", agent.after_compare({"reuse": "different"}) == "retrieve")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    test_statements()
    asyncio.run(test_repeats())
    test_words()
    test_nodes()
    asyncio.run(test_agent())
    print(f"{checks - len(failures)}/{checks} passed")
    print("\n".join(f"   FAILED: {f}" for f in failures[:20]) or "   no failures")
    sys.exit(bool(failures))
