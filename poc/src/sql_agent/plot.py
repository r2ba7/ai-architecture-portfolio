"""plot_data: the chart of a query result, decided by code from the result's shape, without an LLM.

    line  a time column (a date, or a year or month) and 1 to 3 number columns, 2 to 100 rows
    bar   one text column with a different value in every row (of a code and a name: the name)
          and 1 to 3 number columns, 2 to 20 rows
    none  anything else: one row, a result that was cut off, only text, only ids

The numbers are the result's own, so a chart can't show a number no query returned. The frontend
draws it; one y column per series, in the order of the result.
"""

import re
from datetime import date, datetime
from decimal import Decimal
from typing import Any

from .database import QueryResult
from .schemas import PlotData

MAX_BARS = 20
MAX_POINTS = 100
MAX_SERIES = 3
TIME_NAMES = re.compile(r"(^|_)(year|month|day|date|week|quarter|period)(_|$)")
YEAR_MONTH = re.compile(r"^\d{4}(-\d{2})?(-\d{2})?$")  # "2022", "2022-03", "2022-03-01"


def plot_of(result: QueryResult, title: str) -> PlotData | None:
    """The chart of one result, or None if it has no fitting shape."""
    rows = result.rows
    if result.truncated or len(rows) < 2 or len(rows) > MAX_POINTS:
        return None
    columns = [c.lower() for c in result.columns]
    numbers = [i for i, c in enumerate(columns) if _is_number_column(c, [r[i] for r in rows])]
    time = next((i for i, c in enumerate(columns) if _is_time_column(c, [r[i] for r in rows])), None)
    if time is not None:
        series = [i for i in numbers if i != time][:MAX_SERIES]
        if not series:
            return None
        points = sorted(rows, key=lambda r: _x(r[time]))  # queries often list the newest first
        return _plot("line", title, result.columns, time, series, points)
    labels = [i for i, c in enumerate(columns) if i not in numbers and _is_label_column([r[i] for r in rows])]
    if len(labels) > 1:  # a code and a name, like customer_id and company_name: the name says more
        labels = [i for i in labels if not columns[i].endswith("_id")]
    if len(labels) > 1:
        labels = [i for i in labels if "name" in columns[i]]
    if len(labels) != 1 or len(rows) > MAX_BARS:
        return None
    series = numbers[:MAX_SERIES]
    return _plot("bar", title, result.columns, labels[0], series, rows) if series else None


def _plot(kind: str, title: str, columns: list[str], x: int, series: list[int], rows: list[list[Any]]) -> PlotData:
    return PlotData(kind=kind, title=title, x=columns[x], y=[columns[i] for i in series],
                    rows=[[_x(r[x]), *(_number(r[i]) for i in series)] for r in rows])


def _is_number_column(name: str, values: list[Any]) -> bool:
    """Numbers that mean an amount, not an id or a code."""
    if name == "id" or name.endswith("_id") or name in ("ship_via", "reports_to"):
        return False
    return all(isinstance(v, int | float | Decimal) and not isinstance(v, bool) for v in values if v is not None) \
        and any(v is not None for v in values)


def _is_time_column(name: str, values: list[Any]) -> bool:
    if all(isinstance(v, date | datetime) for v in values):
        return True
    # A year as a number (EXTRACT(YEAR ...)) or "2022-03" as text, if the column says it is a time.
    return bool(TIME_NAMES.search(name)) and all(
        (isinstance(v, int | float | Decimal) and not isinstance(v, bool) and 1900 <= float(v) <= 2100)
        or (isinstance(v, str) and YEAR_MONTH.match(v.strip())) for v in values)


def _is_label_column(values: list[Any]) -> bool:
    texts = [v for v in values if isinstance(v, str) and v.strip()]
    return len(texts) == len(values) and len(set(texts)) == len(texts)


def _x(value: Any) -> str | float:
    """A date without a midnight time, a year as a whole number."""
    if isinstance(value, datetime):
        return value.date().isoformat() if value.time() == datetime.min.time() else value.isoformat(sep=" ")
    if isinstance(value, date):
        return value.isoformat()
    if isinstance(value, int | float | Decimal) and not isinstance(value, bool):
        return int(value) if float(value).is_integer() else float(value)
    return " ".join(str(value).split())


def _number(value: Any) -> float | None:
    return None if value is None else round(float(value), 2)
