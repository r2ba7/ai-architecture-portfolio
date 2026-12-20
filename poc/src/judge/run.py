"""The judge: a batch job that scores saved answers. It is not part of answering a message.

    saved answer + its evidence -> Qwen: every claim with its evidence, rationale, then
                                   faithful / relevant / complete
    failed or thumbs down       -> Qwen again: what went wrong
    -> logs.judgements, one row per answer, model and prompt version

It passes only if all three are true. The judge doesn't see the thumbs when it scores, so that the two
can be compared. Already judged answers are skipped, so it can be stopped and started at any time; a
changed prompt judges everything again and keeps the old scores.

It is meant to run at the end of the day and isn't scheduled yet. Qwen must be running, and is shared
with the chat, so run it when nobody is asking.

Run:  uv run judge [--limit 20]
"""

import argparse
import asyncio
import sys
import time

import httpx
import openai
from langchain_core.prompts import ChatPromptTemplate
from psycopg import AsyncConnection
from pydantic import BaseModel

from chat.nodes import NodeStore
from ingestion.storage import LocalStorage
from ops_assistant.loop import selector_loop
from prompt_tracking.prompt import Prompt
from sql_agent.llm import GatewayChat

from . import settings
from .prompts import CAUSE, SCORE, Reason, Score
from .turns import Turn, as_list, earlier, evidence, shorten, to_judge

# Changes with either prompt. MLflow has the text of every version under these fingerprints.
PROMPT_VERSION = f"{SCORE.fingerprint}+{CAUSE.fingerprint}"

SAVE = """
INSERT INTO logs.judgements
    (conversation_id, turn, rationale, faithful, relevant, complete, cause, model, prompt_version)
VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s) ON CONFLICT DO NOTHING"""


class NoVerdict(Exception):
    """The model's form could not be read."""


class Judge:
    def __init__(self, http: httpx.AsyncClient) -> None:
        self._llm = GatewayChat(
            base_url=f"{settings.QWEN_URL}/v1", api_key="not-needed", model=settings.MODEL,
            temperature=0, seed=0, max_tokens=settings.MAX_OUTPUT_TOKENS, timeout=settings.TIMEOUT_S,
            max_retries=1, http_async_client=http,
            # It reasons in the rationale. Its own thinking phase would use up the tokens.
            extra_body={"chat_template_kwargs": {"enable_thinking": False}})

    async def _ask[T: BaseModel](self, prompt: Prompt, form: type[T], **values: str) -> T:
        messages = ChatPromptTemplate.from_messages(
            [("system", prompt.system), ("human", prompt.user)]).format_messages(**values)
        result = await self._llm.with_structured_output(
            form, method="json_schema", include_raw=True).ainvoke(messages)
        if result["parsed"] is None:
            raise NoVerdict(type(result["parsing_error"]).__name__)
        return result["parsed"]

    async def judge(self, turn: Turn, before: str, found: str) -> tuple[Score, str | None]:
        """The score, and the cause if it failed or the user gave a thumbs down."""
        nothing = SCORE.texts["nothing"]
        shared = {"message": turn.message, "questions": as_list(turn.questions), "evidence": found or nothing,
                  "answer": shorten(turn.answer, settings.MAX_ANSWER_CHARS)}
        score = checked(await self._ask(SCORE, Score, earlier=before or nothing, **shared))
        problems = []
        if not passed(score):
            problems.append(CAUSE.texts["failed"].format(rationale=score.rationale))
        if turn.feedback == "down":
            problems.append(CAUSE.texts["thumbs_down"])
        if not problems:
            return score, None
        reason = await self._ask(CAUSE, Reason, problem="\n".join(problems), **shared)
        return score, reason.cause


def checked(score: Score) -> Score:
    """One unsupported claim makes the answer unfaithful, also if the model forgot that at the end. The
    claims themselves go into the rationale, which is what is saved."""
    wrong = [c.claim for c in score.claims if not c.supported]
    rationale = score.rationale + "".join(f"\nNot supported: {claim}" for claim in wrong)
    return score.model_copy(update={"faithful": score.faithful and not wrong, "rationale": rationale})


def passed(score: Score) -> bool:
    return score.faithful and score.relevant and score.complete


def show_progress(done: int, total: int, good: int, failed: int, start: float) -> None:
    filled = round(20 * done / total)
    seconds = time.monotonic() - start
    left = f", about {seconds / done * (total - done) / 60:.0f} min left" if 0 < done < total else ""
    print(f"judge [{'#' * filled:-<20}] {done}/{total} {done / total:.0%}  {good} passed, {failed} failed, "
          f"{done - good - failed} without a score  {seconds:.0f} s{left}", flush=True)


async def run(limit: int | None) -> int:
    if not settings.DB_PASSWORD:
        sys.exit("JUDGE_DB_PASSWORD is not in .env. Run: uv run python scripts/setup_monitoring_db.py")
    store = NodeStore(LocalStorage(settings.STORAGE_DIR))
    async with (
        httpx.AsyncClient(timeout=settings.TIMEOUT_S) as http,
        await AsyncConnection.connect(
            settings.DB_CONNINFO, password=settings.DB_PASSWORD, autocommit=True) as conn,
    ):
        try:
            (await http.get(f"{settings.QWEN_URL}/health")).raise_for_status()
        except httpx.HTTPError:
            sys.exit("Qwen is not running, so nothing was judged. Run: uv run qwen-svc")
        turns = await to_judge(conn, limit, PROMPT_VERSION)
        if not turns:
            print("No new answers to judge.")
            return 0
        judge, start = Judge(http), time.monotonic()
        good = failed = 0
        labelled: list[bool] = []  # does the judge agree with the thumb?
        for done, turn in enumerate(turns, start=1):
            try:
                score, cause = await judge.judge(
                    turn, await earlier(conn, turn), await evidence(conn, store, turn))
            except openai.APIConnectionError:
                print("Qwen stopped answering. Run it again later: the scores so far are saved.")
                return 1
            except (NoVerdict, openai.OpenAIError, OSError) as e:
                # It stays unjudged, and the next run tries it again.
                print(f"   {turn.conversation_id} turn {turn.turn}: no score ({type(e).__name__})")
            else:
                await conn.execute(SAVE, (
                    turn.conversation_id, turn.turn, score.rationale, score.faithful, score.relevant,
                    score.complete, cause, settings.MODEL, PROMPT_VERSION))
                good += passed(score)
                failed += not passed(score)
                if turn.feedback:
                    labelled.append(passed(score) == (turn.feedback == "up"))
            show_progress(done, len(turns), good, failed, start)
    print(f"\n{good} of {good + failed} answers passed.")
    if labelled:
        print(f"The judge agrees with the user's thumb for {sum(labelled)} of {len(labelled)} rated answers.")
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description="Judge saved answers that have no score yet")
    parser.add_argument("--limit", type=int, help="at most this many, the oldest first")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(asyncio.run(run(args.limit), loop_factory=selector_loop))


if __name__ == "__main__":
    main()
