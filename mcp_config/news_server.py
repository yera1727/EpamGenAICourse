"""Keyless news MCP server (stdio transport).

Run standalone for testing:  python mcp_config/news_server.py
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

from mcp_config.providers import news_feeds  # noqa: E402

mcp = FastMCP("news")


@mcp.tool()
def get_top_headlines(limit: int = 10) -> dict[str, Any]:
    """Latest top headlines with title, summary, source, link and publish time."""
    try:
        return news_feeds.top_headlines(limit)
    except news_feeds.NewsError as exc:
        raise ToolError(str(exc)) from exc


@mcp.tool()
def search_news(query: str, limit: int = 10) -> dict[str, Any]:
    """Recent news articles about a topic, newest first."""
    try:
        return news_feeds.search_news(query, limit)
    except news_feeds.NewsError as exc:
        raise ToolError(str(exc)) from exc


if __name__ == "__main__":
    mcp.run()  # stdio
