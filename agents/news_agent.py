"""News agent: talks to the news MCP server and writes the answer."""
from __future__ import annotations

from typing import Any

from agents.base import AgentResult
from agents.cache import TTLCache
from agents.intent import NewsSlots
from agents.mcp_client import MCPClientManager, MCPConnectionError, MCPToolError, TimedCall
from mcp_config.providers import news_feeds

CACHE_TTL = 300  # 5 minutes
FETCH_LIMIT = 25
PAGE_SIZE = 5


class NewsAgent:
    name = "news-agent"
    server = "news"

    def __init__(self, mcp: MCPClientManager, cache: TTLCache):
        self.mcp = mcp
        self.cache = cache

    def _fetch(self, topic: str | None, trace: list[str]) -> tuple[dict[str, Any], bool]:
        tool, args = ("search_news", {"query": topic, "limit": FETCH_LIMIT}) if topic else (
            "get_top_headlines", {"limit": FETCH_LIMIT})
        key = TTLCache.key("news", tool, args)
        cached = self.cache.get(key)
        if cached is not None:
            trace.append(f"{self.name}: cache hit for {tool}({topic or ''!r})")
            return cached, False

        fallback = False
        try:
            with TimedCall() as t:
                data = self.mcp.call_tool(self.server, tool, args)
            trace.append(f"{self.name} → MCP[{self.server}].{tool}({topic or ''!r}) in {t.seconds:.2f}s via {data.get('provider')}")
        except MCPToolError:
            raise
        except MCPConnectionError as exc:
            trace.append(f"{self.name}: MCP server unavailable ({exc}) → fallback: direct RSS fetch")
            try:
                data = news_feeds.search_news(topic, FETCH_LIMIT) if topic else news_feeds.top_headlines(FETCH_LIMIT)
            except news_feeds.NewsError as nerr:
                raise MCPToolError(str(nerr)) from nerr
            fallback = True
        if data.get("fallback_used"):
            trace.append(f"{self.name}: primary feed failed ({'; '.join(data.get('provider_errors', []))}), used {data.get('provider')}")
        if data.get("articles"):
            self.cache.set(key, data, CACHE_TTL)
        return data, fallback

    def run(self, slots: NewsSlots, offset: int = 0) -> AgentResult:
        trace: list[str] = []
        topic = slots.topic
        try:
            data, fallback = self._fetch(topic, trace)
        except MCPToolError as exc:
            return AgentResult(self.name, "error", False, f"⚠️ News: {exc}", error=str(exc), trace=trace)
        except Exception as exc:  # noqa: BLE001
            return AgentResult(self.name, "error", False, "⚠️ Sorry, news is unavailable right now.",
                               error=repr(exc), trace=trace + [f"{self.name}: unexpected error {exc!r}"])

        articles = data.get("articles", [])
        page = articles[offset : offset + PAGE_SIZE]
        if not articles:
            return AgentResult(self.name, "news", True, f"I couldn't find any recent news about **{topic}**.",
                               data={"topic": topic, "articles": [], "provider": data.get("provider")}, trace=trace)
        if not page:
            return AgentResult(self.name, "news", True, "That's all the articles I have for now.",
                               data={"topic": topic, "articles": [], "provider": data.get("provider")}, trace=trace)

        what = f"news about **{topic}**" if topic else "top headlines"
        prefix = "More" if offset else "Latest"
        text = f"{prefix} {what} ({offset + 1}–{offset + len(page)} of {len(articles)}, source: {data.get('provider')}):"
        if offset + len(page) < len(articles):
            text += " _Say “more” for more._"
        return AgentResult(
            self.name, "news", True, text,
            data={"topic": topic, "articles": page, "provider": data.get("provider"), "offset": offset,
                  "total": len(articles)},
            fallback_used=fallback, trace=trace,
        )
