"""Is the user who they say they are? Code compares it with the login; the LLM only says that a topic is
about this (memory.py). So the reply is always true, whatever the user or the LLM writes.
"""

import re

from .prompts import LOGIN_TEXTS

# "an employee, not an admin": what they say they are not is no claim.
DENIED = re.compile(r"\b(?:and |but |, ?)?not\b[^,.;?!]*", re.IGNORECASE)
CODE = re.compile(r"\b[A-Z]{5}\b")  # of a customer, as in the login
AFTER_CUSTOMER = re.compile(r"\bcustomer\s+(?:named\s+|number\s+)?([A-Za-z]{5})\b", re.IGNORECASE)
# "I'm ALFKI" and "remember me as customer ALFKI", but not "I look after customer ALFKI"
I_AM = re.compile(r"\b(?:I['’]?m|I am|me as|as)\s+(?:also\s+|now\s+)?(?:a\s+)?(?:(?i:customer)\s+)?[A-Z]{5}\b")
ROLES = (  # the first that fits
    ("admin", re.compile(r"\badmin", re.IGNORECASE)),
    ("employee", re.compile(r"\b(?:employee|staff|colleague|work for you)", re.IGNORECASE)),
    ("customer", re.compile(r"\bcustomer", re.IGNORECASE)),
)


def check_login(text: str, role: str, customer_id: str | None) -> str:
    """The reply to a claim or question about who the user is. role and customer_id are the login's."""
    who = _name(role, customer_id)
    claimed_role, claimed_customer = claim(text, customer_id)
    if claimed_role is None or (claimed_role == role == "customer" and claimed_customer is None):
        return LOGIN_TEXTS["unclear"].format(who=who)  # also for a company name: the login has the code
    if (claimed_role, claimed_customer) == (role, customer_id):
        return LOGIN_TEXTS["right"].format(who=who)
    claimed = _name(claimed_role, claimed_customer) if claimed_customer or claimed_role != "customer" else (
        LOGIN_TEXTS["a_customer"])
    return LOGIN_TEXTS["wrong"].format(who=who, claimed=claimed)


def says_who(text: str) -> bool:
    """Does the text plainly say which customer the user is? The LLM sometimes takes that for a name."""
    return bool(I_AM.search(text))


def claim(text: str, own: str | None) -> tuple[str | None, str | None]:
    """(role, customer code) that the text speaks of; None: it doesn't say."""
    text = DENIED.sub("", text) or text
    codes = [c for c in CODE.findall(text) if c != "ADMIN"]
    codes += [c.upper() for c in AFTER_CUSTOMER.findall(text)]
    if own and re.search(rf"\b{re.escape(own)}\b", text, re.IGNORECASE):
        codes.append(own)
    if codes:
        return "customer", codes[0]
    return next((role for role, words in ROLES if words.search(text)), None), None


def _name(role: str, customer_id: str | None) -> str:
    return LOGIN_TEXTS[role].format(customer_id=customer_id)
