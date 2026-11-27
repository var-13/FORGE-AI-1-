"""Safe CSV lookup tool scoped strictly to authorized CSV files inside docs_dir."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from forgeai.core.exceptions import ToolExecutionError
from forgeai.tools.base import BaseTool, ToolContext, ToolSpec


class CsvLookupTool(BaseTool):
    spec = ToolSpec(
        name="csv_lookup",
        description="Search and filter rows from authorized CSV files in the knowledge folder.",
        when_to_use="Attach ONLY when the document folder contains structured CSV tables (e.g., catalogues, inventories, directories).",
        parameters_schema={
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Keyword, part number, or value to match across columns."},
                "file_name": {"type": "string", "description": "Optional specific CSV filename relative to docs_dir."},
                "column": {"type": "string", "description": "Optional column name to restrict matching."},
                "limit": {"type": "integer", "description": "Max rows to return (1-20)."},
            },
            "required": ["query"],
        },
    )

    def execute(self, arguments: dict[str, Any], context: ToolContext) -> str:
        if context.docs_dir is None or not context.docs_dir.exists():
            raise ToolExecutionError("csv_lookup requires a valid docs_dir in ToolContext.")

        query = str(arguments.get("query", "")).strip()
        if not query:
            raise ToolExecutionError("csv_lookup requires a non-empty 'query' argument.")

        limit = int(arguments.get("limit", 10))
        limit = max(1, min(limit, 20))
        column_filter = str(arguments.get("column", "")).strip() or None
        file_name = str(arguments.get("file_name", "")).strip() or None

        base_dir = context.docs_dir.resolve()
        csv_files = sorted(base_dir.rglob("*.csv"))
        if context.allowed_sources:
            allowed = set(context.allowed_sources)
            csv_files = [p for p in csv_files if p.relative_to(base_dir).as_posix() in allowed]

        if file_name:
            requested = (base_dir / file_name).resolve()
            if not str(requested).startswith(str(base_dir)):
                raise ToolExecutionError("Path traversal blocked in csv_lookup.")
            csv_files = [p for p in csv_files if p == requested or p.name == Path(file_name).name]

        if not csv_files:
            return json.dumps({"matches": [], "note": "No authorized CSV files found."})

        q_lower = query.lower()
        q_tokens = [tok for tok in q_lower.split() if len(tok) >= 2]
        matches: list[dict[str, Any]] = []

        for csv_path in csv_files:
            rel_name = csv_path.relative_to(base_dir).as_posix()
            with csv_path.open("r", encoding="utf-8-sig", newline="") as fh:
                reader = csv.DictReader(fh)
                for idx, row in enumerate(reader, start=1):
                    if column_filter and column_filter in row:
                        haystack = str(row[column_filter] or "").lower()
                    else:
                        haystack = " ".join(str(v or "") for v in row.values()).lower()

                    if q_lower in haystack or (q_tokens and all(t in haystack for t in q_tokens)):
                        matches.append({"source_file": rel_name, "row": idx, "data": dict(row)})
                        if len(matches) >= limit:
                            return json.dumps({"matches": matches}, ensure_ascii=False)

        return json.dumps({"matches": matches, "count": len(matches)}, ensure_ascii=False)
