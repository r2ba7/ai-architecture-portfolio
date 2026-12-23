"""Finds mistakes that PostgreSQL runs without complaint, but that give wrong numbers.

Totals: joining orders with order_details repeats every order once per line, so COUNT(o.order_id)
and SUM(o.freight) come out far too high. The foreign keys tell which side of a join is repeated.

Discounts: unit_price * quantity of an order line is not what the customer paid.

IDs: order_id * unit_price runs, but means nothing.

Filters: leaving out discontinued products also leaves out what they sold in the past. And a small
model sometimes limits the dates ("since 2022") though the question is about all of them.

Names: a small model sometimes miscopies one ("Davalio" for "Davolio") and then finds nothing.

Dates: order_date <= DATE '2023-10-28' means midnight, so it misses everything later that day.
"""

import difflib
import re
from collections.abc import Iterable

import sqlglot
from sqlglot import exp

from .database import Table
from .guardrails import DIALECT, SqlRejected, visible_ctes

DAY = re.compile(r"\d{4}-\d{2}-\d{2}")
BEFORE_DISCOUNT = {"gross", "list", "before", "undiscounted", "full"}  # in the column alias
ABOUT_CATALOG = re.compile(r"discontinu|active|current|still|no longer|available|in stock", re.IGNORECASE)
# "per year" groups the dates, it doesn't limit them.
GROUPING = re.compile(
    r"\b(per|each|every|by|for each|in each) (calendar )?(day|week|month|quarter|year)\b"
    r"|\b(daily|weekly|monthly|quarterly|yearly|annual|annually)\b|\byear[- ]by[- ]year\b", re.IGNORECASE)
ABOUT_TIME = re.compile(
    r"\b(19|20)\d\d\b|\d{1,2}[./-]\d{1,2}|\b(january|february|march|april|may|june|july|august|september|october"
    r"|november|december|(jan|feb|mar|apr|jun|jul|aug|sept?|oct|nov|dec)\b|to(day|night)|yesterday|tomorrow|now"
    r"|current\w*|recent\w*|late\w*|last|past|previous|next|this|ago|since|until|till|before|after|between|during"
    r"|old\w*|new\w*|first|early|earli\w+|still|yet|already|overdue|season\w*|spring|summer|autumn|fall|winter"
    r"|christmas|easter|weekends?|\w+days?|weeks?|months?|quarters?|years?|q[1-4]|h[12]|decade\w*|century)\b",
    re.IGNORECASE)
LINE_WORDS = {"line", "lines", "item", "items"}


def check_discount(query: str) -> None:
    """Raise SqlRejected if an amount of order lines leaves out the discount."""
    for select in sqlglot.parse_one(query, read=DIALECT).find_all(exp.Select):
        if not any(t.name.lower() == "order_details" for t in select.find_all(exp.Table)
                   if t.parent_select is select):
            continue
        for product in select.find_all(exp.Mul):
            if product.parent_select is not select or isinstance(product.parent, exp.Mul | exp.Paren):
                continue  # only the outermost one holds the whole formula
            names = {c.name.lower() for c in product.find_all(exp.Column)}
            alias = product.find_ancestor(exp.Alias)
            words = set(alias.alias.lower().split("_")) if alias else set()
            if ({"unit_price", "quantity"} <= names and "discount" not in names
                    and not words & BEFORE_DISCOUNT):
                raise SqlRejected(
                    "The amount leaves out the discount. Use unit_price * quantity * (1 - discount). Only "
                    "if the question asks for amounts before discount, name the column gross_amount.")


def check_ids(query: str) -> None:
    """Raise SqlRejected if a query calculates with an ID, such as order_id * unit_price."""
    for node in sqlglot.parse_one(query, read=DIALECT).find_all(exp.Mul, exp.Sum, exp.Avg):
        operands = (node.left, node.right) if isinstance(node, exp.Mul) else (node.this,)
        for operand in operands:
            if isinstance(operand, exp.Column) and operand.name.lower().endswith("_id"):
                raise SqlRejected(
                    f"{operand.name} is only a number that identifies a row, so calculating with it gives "
                    "nonsense. The amount of an order line is unit_price * quantity * (1 - discount).")


def check_filters(query: str, question: str) -> None:
    """Raise SqlRejected if sales are limited to active products and nobody asked for that."""
    tree = sqlglot.parse_one(query, read=DIALECT)
    sales = any(t.name.lower() == "order_details" for t in tree.find_all(exp.Table))
    filtered = any(c.name.lower() == "discontinued" for where in tree.find_all(exp.Where, exp.Join)
                   for c in where.find_all(exp.Column))
    if sales and filtered and not ABOUT_CATALOG.search(question):
        raise SqlRejected("The question doesn't ask to leave out discontinued products, and their past "
                          "sales count too. Remove that filter.")


def check_period(query: str, question: str, catalog: dict[str, Table]) -> None:
    """Raise SqlRejected if dates are limited and the question has no word about time."""
    if ABOUT_TIME.search(GROUPING.sub(" ", question)):
        return
    tree = sqlglot.parse_one(query, read=DIALECT)
    used = {t.name.lower() for t in tree.find_all(exp.Table)} & set(catalog)
    dates = {c.name for t in used for c in catalog[t].columns if c.type.startswith(("timestamp", "date"))}

    def has_date(part: exp.Expression) -> bool:
        return any(c.name.lower() in dates for c in part.find_all(exp.Column))

    for clause in tree.find_all(exp.Where, exp.Having, exp.Join):
        for node in clause.find_all(exp.GT, exp.GTE, exp.LT, exp.LTE, exp.EQ, exp.NEQ, exp.Between, exp.In):
            sides = [x for x in node.iter_expressions()]
            limited = [x for x in sides if has_date(x)]
            fixed = [x for x in sides if not has_date(x) and x.find(exp.Literal)]
            if limited and fixed:
                raise SqlRejected(
                    f"The question doesn't name a period, but the query only counts "
                    f"{node.sql(dialect=DIALECT)}. Remove that filter. Only if the question really asks for "
                    "that period, send the same query again.")


def check_placeholders(query: str) -> None:
    """Raise SqlRejected if a value of a similar question's query was not filled in."""
    for value in sqlglot.parse_one(query, read=DIALECT).find_all(exp.Literal):
        if value.is_string and re.search(r"\[[a-z]+\]", value.this):
            raise SqlRejected(f"'{value.this}' is only a placeholder from the earlier question. Put the "
                              "value from the current question there, or remove that filter.")


def name_hint(query: str, question: str) -> str:
    """Point out a text value that is almost, but not exactly, a word of the question."""
    words = set(re.findall(r"[^\W\d_]{4,}", question))
    asked = question.lower()
    for value in sqlglot.parse_one(query, read=DIALECT).find_all(exp.Literal):
        for word in re.findall(r"[^\W\d_]{4,}", value.name) if value.is_string else []:
            if word.lower() in asked or any(w.lower() in word.lower() for w in words):
                continue
            close = difflib.get_close_matches(word, words, n=1, cutoff=0.8)
            if close:
                return f"\nNote: the query says '{word}', but the question says '{close[0]}'. Check the spelling."
    return ""


def respelled(query: str, question: str) -> str | None:
    """The query with a text value spelled as in the question ('Davalio' -> 'Davolio'), or None."""
    words = set(re.findall(r"[^\W\d_]{4,}", question))
    asked = question.lower()
    tree = sqlglot.parse_one(query, read=DIALECT)
    changed = False
    for value in tree.find_all(exp.Literal):
        if not value.is_string:
            continue
        text = value.name
        for word in re.findall(r"[^\W\d_]{4,}", text):
            if word.lower() in asked or any(w.lower() in word.lower() for w in words):
                continue
            close = difflib.get_close_matches(word, words, n=1, cutoff=0.8)
            if close:
                text, changed = text.replace(word, close[0]), True
        value.set("this", text)
    return tree.sql(dialect=DIALECT) if changed else None


def only_numbers(query: str, catalog: dict[str, Table]) -> dict[str, str]:
    """Result columns that are the number of something with a name, like ship_via, if the query
    doesn't use the table with the name: column -> that table. An order has no name."""
    tree = sqlglot.parse_one(query, read=DIALECT)
    used = {t.name.lower() for t in tree.find_all(exp.Table)}
    references = {c.name: c.references.split(".")[0] for t in used & set(catalog)
                  for c in catalog[t].columns if c.references and "int" in c.type}
    shown = [s.unalias().name.lower() for s in tree.selects if isinstance(s.unalias(), exp.Column)]
    return {c: references[c] for c in shown
            if c in references and references[c] in catalog and references[c] not in {*used, "orders"}}


def check_dates(query: str, catalog: dict[str, Table]) -> None:
    """Raise SqlRejected if a timestamp is compared up to, or equal to, a bare date."""
    tree = sqlglot.parse_one(query, read=DIALECT)
    used = {t.name.lower() for t in tree.find_all(exp.Table)} & set(catalog)
    timestamps = {c.name for t in used for c in catalog[t].columns if c.type.startswith("timestamp")}
    for node in tree.find_all(exp.LTE, exp.GTE, exp.EQ, exp.Between):
        column, limit = node.this, node.args.get("high") or node.args.get("expression")
        if isinstance(node, exp.GTE):  # only DATE '...' >= column
            column, limit = limit, column
        if isinstance(column, exp.Column) and column.name.lower() in timestamps and _is_day(limit):
            raise SqlRejected(
                f"{column.name} has a time, and a bare date means midnight: "
                f"{node.sql(dialect=DIALECT)} misses the rest of that day. Use {column.name} >= the "
                f"first day AND {column.name} < the day after the last one.")


def _is_day(value: exp.Expression | None) -> bool:
    while isinstance(value, exp.Cast | exp.Paren):
        value = value.this
    return isinstance(value, exp.Literal) and value.is_string and bool(DAY.fullmatch(value.this))


def check_totals(query: str, catalog: dict[str, Table]) -> None:
    """Raise SqlRejected if a COUNT, SUM or AVG is inflated. The query must be validated."""
    for select in sqlglot.parse_one(query, read=DIALECT).find_all(exp.Select):
        tables = {t.alias_or_name.lower(): t.name.lower() for t in select.find_all(exp.Table)
                  if t.parent_select is select and t.name.lower() in catalog
                  and t.name.lower() not in visible_ctes(t)}
        repeated = _repeated(tables, list(_links(select, tables, catalog)))
        if repeated:
            for total in select.find_all(exp.Count, exp.Sum, exp.Avg):
                if total.parent_select is select and not isinstance(total.parent, exp.Window):
                    _check_total(total, tables, repeated, catalog)


def check_count_label(query: str, catalog: dict[str, Table]) -> None:
    """Raise SqlRejected if a count is named after one thing but counts another, such as
    COUNT(DISTINCT o.order_id) AS customer_count: the user would be told the number of orders as
    the number of customers. Also an average named after a thing whose rows are another table's,
    such as AVG(unit_price * quantity) AS avg_order_value over order lines."""
    for alias in sqlglot.parse_one(query, read=DIALECT).find_all(exp.Alias):
        if isinstance(alias.this, exp.Avg):
            _check_average(alias, catalog)
        count = alias.this
        if not isinstance(count, exp.Count):
            continue
        column = count.this
        if isinstance(column, exp.Distinct):
            column = column.expressions[0] if len(column.expressions) == 1 else None
        if not isinstance(column, exp.Column) or not column.name.lower().endswith("_id"):
            continue
        counted = column.name.lower().removesuffix("_id")
        words = {w.removesuffix("s") for w in alias.alias.lower().split("_")} | set(alias.alias.lower().split("_"))
        named = [t for t in catalog if words & _words(t)]
        counted_table = next((t for t in catalog if counted in _words(t)), None)
        if named and counted_table and not any(counted in _words(t) for t in named):
            raise SqlRejected(
                f"{alias.alias} counts {column.name}, so it is the number of {counted_table}, not of "
                f"{named[0]}: count DISTINCT the key of {named[0]} instead.")


def _check_average(alias: exp.Alias, catalog: dict[str, Table]) -> None:
    select = alias.parent_select  # grouped or not: per order, an AVG over its lines is still one of lines
    if select is None:
        return
    own = {t.name.lower() for t in select.find_all(exp.Table) if t.parent_select is select and t.name.lower() in catalog}
    words = {w.removesuffix("s") for w in alias.alias.lower().split("_")}
    for meant in (t for t in catalog if t not in own and words & _words(t)):
        rows = next((t for t in own if any((c.references or "").split(".")[0] == meant
                                           for c in catalog[t].columns)), None)
        if rows:
            raise SqlRejected(
                f"{alias.this.sql(dialect=DIALECT)} AS {alias.alias} is an average over rows of {rows}, not "
                f"over {meant}: add up per row of {meant} in a subquery first, then take the AVG, like "
                f"SELECT AVG(total) AS {alias.alias} FROM (SELECT SUM(...) AS total FROM {rows} "
                f"GROUP BY <key of {meant}>) AS per_row.")


def _links(
    select: exp.Select, tables: dict[str, str], catalog: dict[str, Table]
) -> Iterable[tuple[str, str]]:
    """(child, parent) aliases joined over a foreign key, e.g. (od, o)."""
    pairs: list[tuple[str, str, str, str]] = []
    for equal in select.find_all(exp.EQ):
        left, right = equal.this, equal.expression
        if (equal.parent_select is select and isinstance(left, exp.Column)
                and isinstance(right, exp.Column)):
            a, b = _owner(left, tables, catalog), _owner(right, tables, catalog)
            if a and b and a != b:
                pairs.append((a, left.name.lower(), b, right.name.lower()))
    for join in select.args.get("joins") or []:
        for column in join.args.get("using") or []:
            name = column.name.lower()
            owners = [a for a, t in tables.items() if name in catalog[t].column_names]
            pairs += [(a, name, b, name) for a in owners for b in owners if a < b]
    for a, a_column, b, b_column in pairs:
        if _references(catalog[tables[a]], a_column) == f"{tables[b]}.{b_column}":
            yield a, b
        elif _references(catalog[tables[b]], b_column) == f"{tables[a]}.{a_column}":
            yield b, a


def _references(table: Table, column: str) -> str | None:
    return next((c.references for c in table.columns if c.name == column), None)


def _repeated(tables: dict[str, str], links: list[tuple[str, str]]) -> set[str]:
    """Aliases whose rows appear more than once: somewhere on the way from them to the other
    tables, the join goes from a parent to its many children."""

    def repeats(start: str) -> bool:
        seen, todo = {start}, [start]
        while todo:
            here = todo.pop()
            for child, parent in links:
                if parent == here and child not in seen:
                    return True
                if child == here and parent not in seen:
                    seen.add(parent)
                    todo.append(parent)
        return False

    return {a for a in tables if repeats(a)}


def _owner(column: exp.Column, tables: dict[str, str], catalog: dict[str, Table]) -> str | None:
    """The alias a column belongs to, if that is clear."""
    if column.table:
        return column.table.lower() if column.table.lower() in tables else None
    owners = [a for a, t in tables.items() if column.name.lower() in catalog[t].column_names]
    return owners[0] if len(owners) == 1 else None


def _check_total(
    total: exp.Expression, tables: dict[str, str], repeated: set[str], catalog: dict[str, Table]
) -> None:
    if isinstance(total.this, exp.Distinct):
        return
    written = total.sql(dialect=DIALECT)
    many = ", ".join(sorted(tables[a] for a in tables if a not in repeated)) or "the other table"
    owners = {_owner(c, tables, catalog) for c in total.find_all(exp.Column)}
    if owners and owners <= repeated:
        one = ", ".join(sorted(tables[a] for a in owners if a))
        raise SqlRejected(
            f"{written} is too high: the join with {many} repeats each row of {one}. To count, use "
            f"COUNT(DISTINCT key). To add up or average, run a separate query on {one} without {many}.")
    # COUNT(*) AS total_orders or AVG(line amount) AS avg_order_value: right sum, wrong name.
    label = _label(total)
    if isinstance(total, exp.Sum) or not label:
        return
    words = set(label.lower().split("_"))
    meant = next((tables[a] for a in sorted(repeated) if words & _words(tables[a])), None)
    others = LINE_WORDS.union(*(_words(tables[a]) for a in tables if a not in repeated))
    if meant and not words & (others - _words(meant)):
        fix = ("use COUNT(DISTINCT key)" if isinstance(total, exp.Count)
               else f"add up per row of {meant} in a subquery first, then take the AVG")
        raise SqlRejected(f"{written} AS {label} works on rows of {many}, not on {meant}: {fix}.")


def _label(total: exp.Expression) -> str:
    """The name of a total: its alias, or that of the subquery it is the only column of, as in
    (SELECT COUNT(*) FROM orders JOIN order_details ...) AS order_count."""
    if isinstance(total.parent, exp.Alias):
        return total.parent.alias
    select = total.parent
    if not (isinstance(select, exp.Select) and len(select.expressions) == 1
            and isinstance(select.parent, exp.Subquery)):
        return ""
    subquery = select.parent
    return subquery.parent.alias if isinstance(subquery.parent, exp.Alias) else subquery.alias


def _words(table: str) -> set[str]:
    """orders -> {orders, order}"""
    words = set(table.split("_"))
    return words | {"category" if w == "categories" else w.removesuffix("s") for w in words}
