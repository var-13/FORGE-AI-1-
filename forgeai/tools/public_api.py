"""Keyless public HTTP API tool (Open-Meteo weather lookup) with strict host allowlist."""

from __future__ import annotations

import json
from typing import Any

import httpx

from forgeai.core.exceptions import ToolExecutionError
from forgeai.tools.base import BaseTool, ToolContext, ToolSpec

_ALLOWED_BASE_URLS = (
    "https://geocoding-api.open-meteo.com/v1/search",
    "https://api.open-meteo.com/v1/forecast",
)


class PublicApiTool(BaseTool):
    spec = ToolSpec(
        name="public_weather_api",
        description="Fetch current weather forecast from the keyless Open-Meteo public HTTP API for a city or coordinates.",
        when_to_use="Attach ONLY when the brief explicitly asks for weather, port/sea weather conditions, or meteorological data.",
        parameters_schema={
            "type": "object",
            "properties": {
                "location": {"type": "string", "description": "City or port name, e.g., 'Singapore' or 'Rotterdam'."},
                "latitude": {"type": "number", "description": "Optional latitude if already known."},
                "longitude": {"type": "number", "description": "Optional longitude if already known."},
            },
        },
    )

    def execute(self, arguments: dict[str, Any], context: ToolContext) -> str:
        location = str(arguments.get("location", "")).strip()
        lat = arguments.get("latitude")
        lon = arguments.get("longitude")

        try:
            with httpx.Client(timeout=context.timeout_seconds) as client:
                if lat is None or lon is None:
                    if not location:
                        raise ToolExecutionError("Provide either 'location' or both 'latitude' and 'longitude'.")
                    geo_url = _ALLOWED_BASE_URLS[0]
                    geo_resp = client.get(geo_url, params={"name": location, "count": 1, "format": "json"})
                    geo_resp.raise_for_status()
                    geo_data = geo_resp.json()
                    results = geo_data.get("results") or []
                    if not results:
                        return json.dumps({"error": f"Location '{location}' not found."})
                    lat = results[0]["latitude"]
                    lon = results[0]["longitude"]
                    resolved_name = f"{results[0].get('name', location)}, {results[0].get('country', '')}".strip(", ")
                else:
                    resolved_name = location or f"{lat},{lon}"

                weather_url = _ALLOWED_BASE_URLS[1]
                w_resp = client.get(
                    weather_url,
                    params={
                        "latitude": float(lat),
                        "longitude": float(lon),
                        "current": "temperature_2m,wind_speed_10m,weather_code",
                    },
                )
                w_resp.raise_for_status()
                w_data = w_resp.json()
        except httpx.HTTPError as exc:
            raise ToolExecutionError(f"Public weather API request failed: {exc}") from exc

        current = w_data.get("current", {})
        return json.dumps(
            {
                "location": resolved_name,
                "latitude": lat,
                "longitude": lon,
                "temperature_c": current.get("temperature_2m"),
                "wind_speed_kmh": current.get("wind_speed_10m"),
                "weather_code": current.get("weather_code"),
                "source": "open-meteo.com",
            }
        )
