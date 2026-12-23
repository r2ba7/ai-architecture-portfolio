"""SQL guardrails: code that decides whether a model-written query may run.

Default deny. The query is parsed into a syntax tree and every node must be on an allowlist:
one SELECT (CTEs, set operations), known tables of the caller's role, known columns, harmless
functions and types. Anything unknown is rejected. What runs is the SQL rendered from the
validated tree, not the model's text, and that rendering is parsed and checked again.
"""

import difflib
import logging
from collections.abc import Iterable
from dataclasses import dataclass

import sqlglot
from sqlglot import exp
from sqlglot.errors import SqlglotError

from .database import Table
from .tables import tables_for

DIALECT = "postgres"
logging.getLogger("sqlglot").setLevel(logging.ERROR)  # its warnings would log rejected SQL
MAX_SQL_CHARS = 4000
MAX_NODES = 1500
MAX_REPAIRS = 3  # column names code corrects in one query
SAME_NAME = 0.9  # how alike a wrong column name and the real one must be for code to correct it


class SqlRejected(Exception):
    """The query broke a rule. The message is written for the model, so it can correct itself."""


class UnknownColumn(SqlRejected):
    """A column that doesn't exist. fix: the one real column it is clearly meant to be, or None."""

    def __init__(self, message: str, column: exp.Column, fix: str | None) -> None:
        super().__init__(message)
        self.column, self.fix = column, fix


@dataclass(frozen=True)
class ValidatedQuery:
    sql: str  # what gets executed, with the enforced LIMIT
    written: str  # the same query without it, for showing to a model
    tables: tuple[str, ...]
    columns: tuple[str, ...]
    rows: int = 0  # at most this many rows are shown; one more is fetched to know if there are more
    repairs: tuple[str, ...] = ()  # what code corrected, e.g. "orderdate -> order_date"


# Structure, operators and literals.
SYNTAX_NODES = {
    exp.Select, exp.Union, exp.Intersect, exp.Except, exp.Subquery, exp.With, exp.CTE,
    exp.From, exp.Join, exp.Lateral, exp.Where, exp.Group, exp.Having, exp.Order, exp.Ordered,
    exp.Limit, exp.Offset, exp.Distinct, exp.Table, exp.TableAlias, exp.Identifier, exp.Column,
    exp.Star, exp.Alias, exp.Literal, exp.Null, exp.Boolean, exp.Paren, exp.Tuple, exp.Var,
    exp.Neg, exp.Not, exp.And, exp.Or, exp.EQ, exp.NEQ, exp.GT, exp.GTE, exp.LT, exp.LTE,
    exp.NullSafeEQ, exp.NullSafeNEQ, exp.Between, exp.In, exp.Is, exp.Like, exp.ILike, exp.Escape,
    exp.RegexpLike, exp.RegexpILike, exp.Exists, exp.Any, exp.All, exp.Add, exp.Sub, exp.Mul,
    exp.Div, exp.Mod, exp.DPipe, exp.Interval, exp.Window, exp.WindowSpec, exp.Filter,
    exp.WithinGroup, exp.GroupingSets, exp.Rollup, exp.Cube, exp.DataType, exp.DataTypeParam,
}

# Functions sqlglot knows by type, with the name shown to the model.
TYPED_FUNCTIONS = {
    exp.Count: "count", exp.Sum: "sum", exp.Avg: "avg", exp.Min: "min", exp.Max: "max",
    exp.Stddev: "stddev", exp.StddevPop: "stddev_pop", exp.StddevSamp: "stddev_samp",
    exp.Variance: "variance", exp.Median: "median", exp.GroupConcat: "string_agg",
    exp.PercentileCont: "percentile_cont", exp.PercentileDisc: "percentile_disc",
    exp.Mode: "mode", exp.LogicalAnd: "bool_and", exp.LogicalOr: "bool_or",
    exp.RowNumber: "row_number", exp.Rank: "rank", exp.DenseRank: "dense_rank",
    exp.PercentRank: "percent_rank", exp.CumeDist: "cume_dist", exp.Ntile: "ntile",
    exp.Lag: "lag", exp.Lead: "lead", exp.FirstValue: "first_value", exp.LastValue: "last_value",
    exp.NthValue: "nth_value",
    exp.Cast: "cast", exp.Case: "case", exp.If: "if", exp.Coalesce: "coalesce",
    exp.Nullif: "nullif", exp.Greatest: "greatest", exp.Least: "least",
    exp.Round: "round", exp.Abs: "abs", exp.Ceil: "ceil", exp.Floor: "floor", exp.Trunc: "trunc",
    exp.Sign: "sign",
    exp.Lower: "lower", exp.Upper: "upper", exp.Initcap: "initcap", exp.Length: "length",
    exp.Trim: "trim", exp.Concat: "concat", exp.ConcatWs: "concat_ws", exp.Substring: "substring",
    exp.Left: "left", exp.Right: "right", exp.StrPosition: "position",
    exp.SplitPart: "split_part", exp.Replace: "replace",
    exp.CurrentDate: "current_date", exp.CurrentTimestamp: "now", exp.Extract: "extract",
    exp.TimestampTrunc: "date_trunc", exp.DateTrunc: "date_trunc", exp.TimeToStr: "to_char",
    exp.ToChar: "to_char", exp.StrToDate: "to_date", exp.DateFromParts: "make_date",
    exp.Date: "date", exp.Array: "array",
}
# Functions sqlglot has no type for: allowed by exact, unquoted, unqualified name.
NAMED_FUNCTIONS = {"age", "date_part"}

ALLOWED_NODES = SYNTAX_NODES | set(TYPED_FUNCTIONS)
FUNCTION_NAMES = set(TYPED_FUNCTIONS.values()) | NAMED_FUNCTIONS

_T = exp.DataType.Type
ALLOWED_TYPES = {
    _T.TEXT, _T.VARCHAR, _T.CHAR, _T.SMALLINT, _T.INT, _T.BIGINT, _T.DECIMAL, _T.FLOAT, _T.DOUBLE,
    _T.DATE, _T.TIME, _T.TIMESTAMP, _T.TIMESTAMPTZ, _T.INTERVAL, _T.BOOLEAN,
}

READ_ONLY = "Only one SELECT statement is allowed (read-only). Nothing can be changed."


def validate(query: str, role: str, catalog: dict[str, Table], max_rows: int) -> ValidatedQuery:
    """Return the query that may run, or raise SqlRejected. Its own LIMIT stays, up to max_rows."""
    allowed = {t: catalog[t] for t in tables_for(role) if t in catalog}
    tree = _parse(query)
    repairs = _repair_columns(tree, allowed)
    _cast_round(tree)
    written = tree.sql(dialect=DIALECT, comments=False)
    rows = _enforce_limit(tree, max_rows)
    rendered = tree.sql(dialect=DIALECT, comments=False)
    # The rendering is what runs, so it must pass the same checks and be stable.
    again = _parse(rendered)
    _check(again, allowed)
    if again.sql(dialect=DIALECT, comments=False) != rendered:
        raise SqlRejected("This query can't be checked reliably. Write it in a simpler way.")
    ctes = {c.alias_or_name for c in tree.find_all(exp.CTE)}
    tables = sorted({t.name.lower() for t in tree.find_all(exp.Table) if t.name.lower() in allowed})
    columns = sorted({c.name for c in tree.find_all(exp.Column) if c.name} - ctes)
    return ValidatedQuery(rendered, written, tuple(tables), tuple(columns), rows, tuple(repairs))


def _repair_columns(tree: exp.Expression, allowed: dict[str, Table]) -> list[str]:
    """Check the query. A column name that is clearly one real column misspelled (orderdate for
    order_date) is corrected by code, which saves an LLM call. Raises SqlRejected for anything else."""
    repairs: list[str] = []
    while True:
        try:
            _check(tree, allowed)
            return repairs
        except UnknownColumn as e:
            if e.fix is None or len(repairs) >= MAX_REPAIRS:
                raise
            repairs.append(f"{e.column.name} -> {e.fix}")
            e.column.set("this", exp.to_identifier(e.fix))


def _cast_round(tree: exp.Expression) -> None:
    """PostgreSQL has ROUND(x, n) only for numeric, so a float would fail: code casts it first."""
    for node in list(tree.find_all(exp.Round)):
        value = node.this
        if node.args.get("decimals") is None or (
                isinstance(value, exp.Cast) and value.to.this == exp.DataType.Type.DECIMAL):
            continue
        node.set("this", exp.Cast(this=value.copy(), to=exp.DataType.build("numeric", dialect=DIALECT)))


def _parse(query: str) -> exp.Expression:
    if len(query) > MAX_SQL_CHARS:
        raise SqlRejected("The query is too long. Write a shorter one.")
    if any(ord(c) < 32 and c not in "\t\n\r" for c in query):
        raise SqlRejected("The query contains control characters.")
    try:
        statements = [s for s in sqlglot.parse(query, read=DIALECT) if s is not None]
    except (SqlglotError, RecursionError) as e:
        detail = ""
        if isinstance(e, SqlglotError) and getattr(e, "errors", None):
            first = e.errors[0]
            detail = f" {first.get('description', '')} near '{first.get('highlight', '')}'"
        raise SqlRejected(f"SQL syntax error.{detail[:160]}") from e
    if len(statements) != 1:
        raise SqlRejected(READ_ONLY)
    return statements[0]


def _check(tree: exp.Expression, allowed: dict[str, Table]) -> None:
    root = tree
    while isinstance(root, exp.Subquery):
        root = root.this
    if not isinstance(root, exp.Select | exp.SetOperation):
        raise SqlRejected(READ_ONLY)
    for count, node in enumerate(tree.walk()):
        if count > MAX_NODES:
            raise SqlRejected("The query is too complex. Write a simpler one.")
        _check_node(node)
    _check_tables(tree, allowed)
    _check_columns(tree, allowed)


def _check_node(node: exp.Expression) -> None:
    if isinstance(node, exp.Anonymous):
        name = node.this
        # A quoted name arrives as an Identifier, a schema-qualified one sits inside a Dot.
        if isinstance(name, str) and name.lower() in NAMED_FUNCTIONS:
            return
        raise SqlRejected(f"Function {_short(name)} is not allowed. {_functions_hint()}")
    if type(node) not in ALLOWED_NODES:
        if isinstance(node, exp.Insert | exp.Update | exp.Delete | exp.Merge | exp.DDL | exp.Command
                      | exp.Into | exp.Lock):
            raise SqlRejected(READ_ONLY)
        if isinstance(node, exp.Fetch):
            raise SqlRejected("Use LIMIT instead of FETCH FIRST.")
        if isinstance(node, exp.Func):
            raise SqlRejected(f"Function {node.sql_name().lower()} is not allowed. {_functions_hint()}")
        raise SqlRejected(f"'{type(node).__name__}' syntax is not allowed. Use plain SELECT syntax.")
    if isinstance(node, exp.DataType) and node.this not in ALLOWED_TYPES:
        raise SqlRejected("This type is not allowed. Use text, integer, numeric, date or timestamp.")
    if isinstance(node, exp.With) and node.args.get("recursive"):
        raise SqlRejected("WITH RECURSIVE is not allowed.")
    if isinstance(node, exp.Lateral) and not isinstance(node.this, exp.Subquery):
        raise SqlRejected("LATERAL is only allowed with a subquery.")


def _check_tables(tree: exp.Expression, allowed: dict[str, Table]) -> None:
    uses_data = False
    for table in tree.find_all(exp.Table):
        if not isinstance(table.this, exp.Identifier):
            raise SqlRejected("Functions can't be used as tables.")
        name = _name(table.this)
        schema = _name(table.args["db"]) if table.args.get("db") else ""
        if table.args.get("catalog") or schema not in ("", "public"):
            raise SqlRejected("Write table names without a schema. Only your tables can be used.")
        if not schema and name in visible_ctes(table):
            continue
        if name not in allowed:
            raise SqlRejected(f"Table {_short(name)} is not available.{_closest(name, allowed)} If the "
                              "question needs it, call cannot_answer with not_in_database.")
        uses_data = True
    if not uses_data:
        raise SqlRejected("The query must read from at least one table.")


def visible_ctes(table: exp.Table) -> set[str]:
    """CTE names that this table reference can mean. Out of scope, PostgreSQL would look for a
    real table of that name, so the name must not be trusted there."""
    names: set[str] = set()
    child: exp.Expression = table
    parent = table.parent
    while parent is not None:
        if isinstance(parent, exp.With):
            # Inside a CTE only the ones defined before it are visible.
            for cte in parent.expressions:
                if cte is child:
                    break
                names.add(_name(cte.args["alias"].this))
            # The With's owner is the next parent: skip it, its CTEs are handled here.
            child, parent = parent.parent, parent.parent.parent if parent.parent else None
            continue
        with_ = parent.args.get("with_")
        if with_ is not None and with_ is not child:
            names.update(_name(cte.args["alias"].this) for cte in with_.expressions)
        child, parent = parent, parent.parent
    return names


def _check_columns(tree: exp.Expression, allowed: dict[str, Table]) -> None:
    """Every column must exist in a table used by the query or be named by the query itself.

    This blocks system columns, whole-row references, keyword functions such as session_user and
    PostgreSQL's row.function notation, and gives the model early feedback on wrong names.
    """
    used = {_name(t.this) for t in tree.find_all(exp.Table)} & set(allowed)
    real = {c for t in used for c in allowed[t].column_names}
    outputs = {_name(a.args["alias"]) for a in tree.find_all(exp.Alias)}
    for alias in tree.find_all(exp.TableAlias):
        outputs.update(_name(c) for c in alias.args.get("columns") or [])
    derived = real | outputs | FUNCTION_NAMES  # an unnamed expression is called after its function

    # What each alias stands for: real tables, or None once it also names a CTE or subquery.
    sources: dict[str, set[str] | None] = {}
    for source in tree.find_all(exp.Table, exp.Subquery, exp.Lateral):
        alias = source.args.get("alias")
        label = _name(alias.this) if alias is not None and alias.this is not None else ""
        table = ""
        if isinstance(source, exp.Table):
            table = _name(source.this)
            label = label or table
            if not source.args.get("db") and table in visible_ctes(source):
                table = ""
        if not label:
            continue
        if table and sources.get(label, set()) is not None:
            sources.setdefault(label, set()).add(table)  # type: ignore[union-attr]
        else:
            sources[label] = None

    for column in tree.find_all(exp.Column):
        if isinstance(column.this, exp.Star):
            continue
        if column.args.get("db") or column.args.get("catalog"):
            raise SqlRejected("Write columns as alias.column, without a schema name.")
        name = _name(column.this)
        qualifier = _name(column.args["table"]) if column.args.get("table") else ""
        if qualifier:
            if qualifier not in sources:
                raise SqlRejected(f"Unknown table or alias {_short(qualifier)}. "
                                  f"Aliases in this query: {', '.join(sorted(sources))}.")
            tables = sources[qualifier]
            valid = derived if tables is None else {
                c for t in tables for c in allowed[t].column_names}
            where = ", ".join(sorted(tables)) if tables else qualifier
        else:
            valid, where = derived, ", ".join(sorted(used))
            if name in sources and name not in real | outputs:
                raise SqlRejected(f"{_short(name)} is a table, not a column. Name its columns.")
        if name not in valid:
            options = valid - FUNCTION_NAMES
            alike = difflib.get_close_matches(name, sorted(options), n=2, cutoff=SAME_NAME)
            raise UnknownColumn(f"Column {_short(name)} does not exist in {where}."
                                f"{_closest(name, options)}{_elsewhere(name, allowed)}",
                                column, alike[0] if len(alike) == 1 else None)


def _enforce_limit(tree: exp.Expression, max_rows: int) -> int:
    """Set the outer LIMIT and return how many rows to show. The query's own LIMIT stays, up to
    max_rows. One extra row tells us whether the result was cut."""
    limit = tree.args.get("limit")
    rows = max_rows
    if limit is not None:
        value = limit.expression
        if not (isinstance(value, exp.Literal) and not value.is_string and value.this.isdigit()):
            raise SqlRejected("LIMIT must be a plain number.")
        if int(value.this) <= max_rows:
            return int(value.this)
        rows = max_rows
    tree.set("limit", exp.Limit(expression=exp.Literal.number(rows + 1)))
    return rows


def _name(identifier: exp.Expression | str) -> str:
    """The name as PostgreSQL resolves it: unquoted names are lower-cased."""
    if isinstance(identifier, exp.Identifier):
        return identifier.this if identifier.args.get("quoted") else identifier.this.lower()
    return str(identifier.name if isinstance(identifier, exp.Expression) else identifier).lower()


def _short(value: object) -> str:
    text = value.name if isinstance(value, exp.Expression) else str(value)
    return f"'{text[:40]}'"


def _closest(name: str, options: Iterable[str]) -> str:
    close = difflib.get_close_matches(name, sorted(options), n=3, cutoff=0.5)
    return f" Did you mean: {', '.join(close)}?" if close else ""


def _elsewhere(name: str, allowed: dict[str, Table]) -> str:
    owners = [t for t, table in allowed.items() if name in table.column_names]
    return f" It exists in: {', '.join(owners)}." if owners else ""


def _functions_hint() -> str:
    return "Use standard aggregate, date, text, numeric and window functions."
