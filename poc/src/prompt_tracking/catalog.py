"""Every prompt of every service. A new prompt must be added here to get a version.

Not in here, because they are not instructions of ours: what tools return (query results and
database errors), document passages, and the fixed replies that go to the user without a model.
"""

import json

from chat.document_agent import ANSWER, REWRITE, VERIFY_ANSWER, VERIFY_SOURCES
from chat.memory import MEMORY_ANSWER, SUMMARIZE, UNDERSTAND
from chat.prompts import ROUTE_PROMPT
from ingestion.description import DESCRIBE
from judge.prompts import CAUSE, SCORE
from models import settings as model_settings
from models.scope import scope_request
from sql_agent.prompts import AGENT, MORE_TABLES, PLAN, REVIEW, REVIEW_REFUSAL, SCOPE, TAKEOVER

from .prompt import Prompt

DECISION_SCOPE = Prompt(
    id="decision.scope.check", purpose="The customer check by OpenDecider-nano. Off by default",
    user=json.dumps(scope_request("{question}"), indent=2))
EMBEDDING_QUERY = Prompt(
    id="embedding.query.prefix", purpose="Put before every question that is embedded for a search",
    user=model_settings.EMBEDDING_QUERY_PREFIX + "{question}")

PROMPTS = (
    UNDERSTAND, ROUTE_PROMPT, MEMORY_ANSWER, SUMMARIZE,
    VERIFY_SOURCES, REWRITE, ANSWER, VERIFY_ANSWER,
    SCOPE, PLAN, MORE_TABLES, AGENT, TAKEOVER, REVIEW, REVIEW_REFUSAL,
    DESCRIBE, SCORE, CAUSE, DECISION_SCOPE, EMBEDDING_QUERY,
)
if len({p.id for p in PROMPTS}) != len(PROMPTS):
    raise ValueError("Two prompts have the same ID")
