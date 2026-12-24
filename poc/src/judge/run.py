"""Judge 3, the user judge: would the user give this answer a thumbs up or a thumbs down?

    message + answer, as the user saw them -> Qwen: rationale, then good or bad
    -> logs.judgements, one row per answer, model and prompt version, and the verdict in Langfuse

A batch job over the saved conversations; nobody waits for it. The thumbs are its labels: up is good, down
is bad. It doesn't see them, so its verdict can be compared with them. The next step, not built yet, is to
fine-tune it on the thumbs so that it judges more like the real users.

Judges 1 and 2 (agents.py) measure the SQL agent and the document agent instead, on test runs.

Already judged answers are skipped, so it can be stopped and started at any time; a changed prompt judges
everything again and keeps the old verdicts. It is meant to run once a week and isn't scheduled
yet. Qwen must be running, and is shared with the chat, so run it when nobody is asking.

Run:  uv run judge [--limit 20]
"""

import argparse
import asyncio
import sys
import time

import httpx
import openai
from psycopg import AsyncConnection
from psycopg.types.json import Jsonb

from chat.trace import start_trace
from ops_assistant.langfuse import langfuse
from ops_assistant.loop import selector_loop

from . import settings
from .llm import Asker, NoVerdict, shorten
from .prompts import USER, Verdict
from .turns import Turn, to_judge

# Changes with the prompt. MLflow has the text of every version under this fingerprint.
PROMPT_VERSION = USER.fingerprint

SAVE = """
INSERT INTO logs.judgements (conversation_id, turn, rationale, passed, model, prompt_version, metadata)
VALUES (%s, %s, %s, %s, %s, %s, %s) ON CONFLICT DO NOTHING"""


class UserJudge:
    def __init__(self, http: httpx.AsyncClient) -> None:
        self._ask = Asker(http)

    async def judge(self, turn: Turn) -> Verdict:
        return await self._ask("judge_user", USER, message=turn.message,
                               answer=shorten(turn.answer, settings.MAX_ANSWER_CHARS))


def show_progress(done: int, total: int, good: int, bad: int, start: float) -> None:
    filled = round(20 * done / total)
    seconds = time.monotonic() - start
    left = f", about {seconds / done * (total - done) / 60:.0f} min left" if 0 < done < total else ""
    print(f"judge [{'#' * filled:-<20}] {done}/{total} {done / total:.0%}  {good} good, {bad} bad, "
          f"{done - good - bad} without a verdict  {seconds:.0f} s{left}", flush=True)


async def run(limit: int | None) -> int:
    if not settings.DB_PASSWORD:
        sys.exit("JUDGE_DB_PASSWORD is not in .env. Run: uv run python scripts/setup_monitoring_db.py")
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
        langfuse.start()  # only the verdict is sent, no text
        judge, start = UserJudge(http), time.monotonic()
        good = bad = 0
        rated: list[bool] = []  # does the judge agree with the thumb?
        for done, turn in enumerate(turns, start=1):
            trace = start_trace()
            try:
                verdict = await judge.judge(turn)
            except openai.APIConnectionError:
                print("Qwen stopped answering. Run it again later: the verdicts so far are saved.")
                return 1
            except (NoVerdict, openai.OpenAIError) as e:
                # It stays unjudged, and the next run tries it again.
                print(f"   {turn.conversation_id} turn {turn.turn}: no verdict ({type(e).__name__})")
            else:
                await conn.execute(SAVE, (turn.conversation_id, turn.turn, verdict.rationale, verdict.good,
                                          settings.MODEL, PROMPT_VERSION,
                                          Jsonb(trace.steps[0].model_dump(mode="json", include={"duration_ms", "llm"}))))
                await langfuse.send_score("user_judge", turn.conversation_id, turn.turn, verdict.good)
                good += verdict.good
                bad += not verdict.good
                if turn.feedback:
                    rated.append(verdict.good == (turn.feedback == "up"))
            show_progress(done, len(turns), good, bad, start)
        await langfuse.stop()
    print(f"\n{good} of {good + bad} answers are good.")
    if rated:
        print(f"The judge agrees with the user's thumb for {sum(rated)} of {len(rated)} rated answers.")
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description="Judge saved answers that have no verdict yet")
    parser.add_argument("--limit", type=int, help="at most this many, the oldest first")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(asyncio.run(run(args.limit), loop_factory=selector_loop))


if __name__ == "__main__":
    main()
