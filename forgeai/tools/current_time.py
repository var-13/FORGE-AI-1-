"""Current date and time lookup tool."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any

from forgeai.tools.base import BaseTool, ToolContext, ToolSpec


class CurrentTimeTool(BaseTool):
    spec = ToolSpec(
        name="current_date",
        description="Return the current UTC and local date/time in ISO-8601 format.",
        when_to_use="Attach ONLY when the brief needs current date comparisons, deadlines, validity checks, or time-sensitive calculations.",
        parameters_schema={"type": "object", "properties": {}},
    )

    def execute(self, arguments: dict[str, Any], context: ToolContext) -> str:
        now_utc = datetime.now(timezone.utc)
        now_local = datetime.now().astimezone()
        return json.dumps(
            {
                "utc_iso": now_utc.isoformat(),
                "utc_date": now_utc.date().isoformat(),
                "local_iso": now_local.isoformat(),
                "local_date": now_local.date().isoformat(),
            }
        )
