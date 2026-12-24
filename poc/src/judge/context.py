"""What an agent had in front of it when it answered, read from the steps it recorded: the context of
judges 1 and 2."""

from collections.abc import Iterable
from typing import Any

from chat.nodes import NodeStore
from sql_agent.database import Table


async def passages(store: NodeStore, steps: Iterable[dict[str, Any]]) -> list[str]:
    """The passages the model was shown, once each."""
    shown: dict[tuple[str, int, tuple[str, ...]], str] = {}
    for step in steps:
        for source in step["input"].get("sources", []) if step["kind"] == "llm" else []:
            key = (source["document_id"], source["version"], tuple(source["node_ids"]))
            if key in shown:
                continue
            nodes = await store.load(source["document_id"], source["version"])
            if found := [nodes[i] for i in source["node_ids"] if i in nodes]:
                shown[key] = f"[Document] {' > '.join(found[0].heading_path)}\n" + "\n".join(n.text for n in found)
    return list(shown.values())


def tables_and_queries(catalog: dict[str, Table], steps: Iterable[dict[str, Any]]) -> list[str]:
    """The tables the agent used, then each query that ran, with its result."""
    steps = list(steps)
    names = dict.fromkeys(t for s in steps if s["kind"] == "sql_part" for t in s["output"].get("tables", []))
    return [_table(catalog[n]) for n in names if n in catalog] + [
        _query(s["input"], s["output"]) for s in steps if s["kind"] == "sql_query" and not s["error"]]


def _table(table: Table) -> str:
    columns = "; ".join(f"{c.name} ({c.description})" if c.description else c.name for c in table.columns)
    return f"[Table] {table.name}: {table.description}. Columns: {columns}"


def _query(inputs: dict[str, Any], output: dict[str, Any]) -> str:
    rows = [" | ".join("NULL" if v is None else str(v) for v in row) for row in output["rows"]]
    more = f", the first {len(rows)} are shown" if output["row_count"] > len(rows) else ""
    return (f"[Database query] {inputs['purpose']}\n{inputs['sql']}\nResult: {output['row_count']} rows{more}\n"
            + "\n".join([" | ".join(output["columns"]), *rows]))
