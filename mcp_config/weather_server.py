"""Open-Meteo weather MCP server (stdio transport).

Run standalone for testing:  python mcp_config/weather_server.py
Inspect with the MCP inspector: npx @modelcontextprotocol/inspector python mcp_config/weather_server.py
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

try:  # mcp >= 2.0 (Python 3.11+)
    from mcp.server.mcpserver import MCPServer as FastMCP  # noqa: E402
    from mcp.server.mcpserver.exceptions import ToolError  # noqa: E402
except ImportError:  # mcp 1.x (Python 3.10)
    from mcp.server.fastmcp import FastMCP  # noqa: E402
    from mcp.server.fastmcp.exceptions import ToolError  # noqa: E402

from mcp_config.providers import open_meteo  # noqa: E402

mcp = FastMCP("open-meteo-weather")


@mcp.tool()
def search_location(name: str, count: int = 5) -> dict[str, Any]:
    """Find places matching a name. Returns coordinates, country and timezone."""
    try:
        return {"results": open_meteo.search_locations(name, count)}
    except open_meteo.WeatherError as exc:
        raise ToolError(str(exc)) from exc


@mcp.tool()
def get_weather(location: str, days: int = 7, units: str = "celsius") -> dict[str, Any]:
    """Current weather plus a daily forecast (1-16 days) for a place name.

    Args:
        location: city name, optionally with country/region, e.g. "Paris, France".
        days: number of forecast days (1-16).
        units: "celsius" or "fahrenheit".
    """
    try:
        return open_meteo.get_weather(location, days, units)
    except open_meteo.WeatherError as exc:
        raise ToolError(str(exc)) from exc


@mcp.tool()
def get_current_weather(location: str, units: str = "celsius") -> dict[str, Any]:
    """Only the current conditions for a place name."""
    try:
        data = open_meteo.get_weather(location, 1, units)
    except open_meteo.WeatherError as exc:
        raise ToolError(str(exc)) from exc
    return {"location": data["location"], "units": data["units"], "current": data["current"]}


if __name__ == "__main__":
    mcp.run()  # stdio
