"""Every prompt of every service. A new prompt must be added here to get a version.

Not in here, because they are not instructions of ours: what tools return (query results and
database errors), document passages, and the fixed replies that go to the user without a model.
"""

import json

from chat.document_agent import ANSWER, REWRITE, VERIFY_ANSWER
from chat.facts import FIND_FACTS, SAME_SUBJECT
from chat.one_step import ONE_STEP
from chat.memory import CLARIFY, CONVERSATION_ANSWER, REWRITE_MESSAGE, SPLIT, SUMMARIZE
from chat.combine import COMBINE  # with its output, as the step sends it
from chat.prompts import INPUT_AGENT_PROMPT, ROUTE_PROMPT, SAME_ANSWER_PROMPT
from ingestion.description import DESCRIBE
from judge.prompts import COMPLETE, USER
from models import settings as model_settings
from models.scope import scope_request
from sql_agent.prompts import AGENT, MORE_TABLES, PLAN, SAME_QUERY, SCOPE, WRITE

from .prompt import Prompt

DECISION_SCOPE = Prompt(
    id="decision.scope.check", purpose="The customer check by OpenDecider-nano. Off by default",
    user=json.dumps(scope_request("{question}"), indent=2))
EMBEDDING_QUERY = Prompt(
    id="embedding.query.prefix", purpose="Put before every question that is embedded for a search",
    user=model_settings.EMBEDDING_QUERY_PREFIX + "{question}")

PROMPTS = (
    INPUT_AGENT_PROMPT, ONE_STEP, REWRITE_MESSAGE, SPLIT, ROUTE_PROMPT, CLARIFY, CONVERSATION_ANSWER, SUMMARIZE,
    FIND_FACTS, SAME_SUBJECT,
    SAME_ANSWER_PROMPT, COMBINE, REWRITE, ANSWER, VERIFY_ANSWER,
    SCOPE, SAME_QUERY, PLAN, MORE_TABLES, AGENT, WRITE,
    DESCRIBE, COMPLETE, USER, DECISION_SCOPE, EMBEDDING_QUERY,
)
if len({p.id for p in PROMPTS}) != len(PROMPTS):
    raise ValueError("Two prompts have the same ID")
