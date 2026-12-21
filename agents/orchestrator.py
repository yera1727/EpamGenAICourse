"""Agent orchestrator.

    user message
        │
        ▼
    intent.parse()  ──►  intents + slots (location, day, focus, topic)
        │
        ▼
    resolve with ConversationContext (follow-ups, "there", pending questions)
        │
        ├──► WeatherAgent ──► MCP "weather" server (Open-Meteo)   ┐ run in
        └──► NewsAgent    ──► MCP "news" server (RSS feeds)       ┘ parallel
        │
        ▼
    aggregate results ──► response {intent, parts[], trace[]}
"""
from __future__ import annotations

import copy
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any

from agents.base import AgentResult
from agents.cache import TTLCache
from agents.intent import NewsSlots, ParsedQuery, WeatherSlots, parse
from agents.mcp_client import MCPClientManager
from agents.news_agent import PAGE_SIZE, NewsAgent
from agents.weather_agent import WeatherAgent

HELP_TEXT = (
    "I'm a weather & news assistant. Try:\n"
    "- *What's the weather in London?*\n"
    "- *Will it rain tomorrow in New York?*\n"
    "- *7-day forecast for Tokyo* · *Compare weather in Paris and Rome*\n"
    "- *What are the latest headlines?* · *News about artificial intelligence*\n"
    "- *Weather in Berlin and the latest tech news*\n\n"
    "Follow-ups work too: *What about Friday?*, *And in Madrid?*, *more*."
)


@dataclass
class ConversationContext:
    last_intents: list[str] = field(default_factory=list)
    last_weather: WeatherSlots | None = None
    last_news: NewsSlots | None = None
    news_offset: int = 0
    pending: str | None = None            # "weather_location"
    pending_weather: WeatherSlots | None = None
    pending_news: NewsSlots | None = None
    turns: int = 0


class Orchestrator:
    def __init__(self, mcp: MCPClientManager, cache: TTLCache | None = None):
        self.cache = cache or TTLCache()
        self.weather_agent = WeatherAgent(mcp, self.cache)
        self.news_agent = NewsAgent(mcp, self.cache)
        self.ctx = ConversationContext()

    def reset(self) -> None:
        self.ctx = ConversationContext()

    # ------------------------------------------------------------------ main
    def handle(self, message: str, units: str = "celsius") -> dict[str, Any]:
        trace: list[str] = []
        pq = parse(message)
        trace.append(f"orchestrator: parsed intent = {pq.intent_label}")
        self.ctx.turns += 1

        special = self._handle_special(pq, trace)
        if special is not None:
            return special

        intents, wslots, nslots, follow_up = self._resolve(pq, message, trace)
        if not intents:
            return self._reply(
                "unknown",
                "I can answer questions about **weather** and **news**. " + HELP_TEXT,
                trace,
            )

        # weather needs a location
        if "weather" in intents and not wslots.locations:
            self.ctx.pending = "weather_location"
            self.ctx.pending_weather = wslots
            self.ctx.pending_news = nslots if "news" in intents else None
            trace.append("orchestrator: weather location missing → asking clarification")
            return self._reply("clarify", "Which city or place should I check the weather for?", trace)

        parts = self._dispatch(intents, wslots, nslots, units, trace)

        # remember context
        self.ctx.pending = None
        self.ctx.last_intents = intents
        if "weather" in intents:
            ok_locs = [p.data["location"]["name"] for p in parts if p.kind == "weather" and p.data]
            remembered = copy.deepcopy(wslots)
            if ok_locs:
                remembered.locations = ok_locs
            self.ctx.last_weather = remembered
        if "news" in intents:
            self.ctx.last_news = nslots

        label = "both" if len(intents) > 1 else intents[0]
        if follow_up:
            label += " (follow-up)"
        return {
            "intent": label,
            "text": "",
            "parts": [p.to_dict() for p in parts],
            "trace": trace + [line for p in parts for line in p.trace],
        }

    # ------------------------------------------------------------------ steps
    def _handle_special(self, pq: ParsedQuery, trace: list[str]) -> dict[str, Any] | None:
        if pq.special == "empty":
            return self._reply("empty", "Please type a question about weather or news.", trace)
        if pq.special == "greeting":
            return self._reply("greeting", "Hi! 👋 " + HELP_TEXT, trace)
        if pq.special == "thanks":
            return self._reply("thanks", "You're welcome! Ask me anything else about weather or news.", trace)
        if pq.special == "help":
            return self._reply("help", HELP_TEXT, trace)
        if pq.special == "more":
            if self.ctx.last_news is None:
                return self._reply("more", "More of what? Ask me for news first, e.g. *latest headlines*.", trace)
            self.ctx.news_offset += PAGE_SIZE
            trace.append(f"orchestrator: 'more' → news page offset {self.ctx.news_offset}")
            res = self.news_agent.run(self.ctx.last_news, offset=self.ctx.news_offset)
            return {"intent": "news (more)", "text": "", "parts": [res.to_dict()], "trace": trace + res.trace}
        return None

    def _resolve(self, pq: ParsedQuery, message: str, trace: list[str]):
        ctx = self.ctx
        intents = list(pq.intents)
        wslots = pq.weather or WeatherSlots()
        nslots = pq.news or NewsSlots()
        follow_up = False

        # answer to "Which city?"
        if ctx.pending == "weather_location" and not intents:
            locs = wslots.locations or [message.strip(" ?!.").title()]
            wslots = ctx.pending_weather or WeatherSlots()
            wslots.locations = locs
            intents = ["weather"] + (["news"] if ctx.pending_news else [])
            nslots = ctx.pending_news or nslots
            trace.append(f"orchestrator: clarification answered → location {locs}")
            return intents, wslots, nslots, True

        if not intents and ctx.last_intents:
            # follow-up without intent keywords: "what about tomorrow?", "and in Paris?"
            follow_up = True
            weather_hint = pq.has_time_expression or wslots.focus or wslots.uses_there
            if ctx.last_intents == ["news"]:
                topic = nslots.topic or (", ".join(wslots.locations) if wslots.locations else None)
                if topic or not weather_hint:
                    nslots = NewsSlots(topic=topic)
                    intents = ["news"]
                else:
                    intents = ["weather"]
            elif ctx.last_intents == ["weather"]:
                intents = ["weather"]
            else:  # last turn was both
                intents = ["weather"] if weather_hint and not wslots.locations else ["weather", "news"]
                if "news" in intents:
                    nslots = NewsSlots(topic=nslots.topic or ", ".join(wslots.locations) or None)
            trace.append(f"orchestrator: no intent keywords → follow-up, inherited intent {intents}")

        if "weather" in intents:
            wslots = self._merge_weather(wslots, follow_up, trace)
        if "news" in intents:
            ctx.news_offset = 0
        return intents, wslots, nslots, follow_up

    def _merge_weather(self, ws: WeatherSlots, follow_up: bool, trace: list[str]) -> WeatherSlots:
        last = self.ctx.last_weather
        ws = copy.deepcopy(ws)
        if (not ws.locations or ws.uses_there) and last and last.locations:
            ws.locations = list(last.locations)
            trace.append(f"orchestrator: location from context → {ws.locations}")
        if ws.when is None:
            if follow_up and last and last.when:
                for f in ("when", "day_offset", "weekday", "range_days", "weekend"):
                    setattr(ws, f, getattr(last, f))
                trace.append(f"orchestrator: time from context → {ws.describe_when()}")
            elif ws.focus in ("rain", "snow", "sun", "wind"):
                ws.when, ws.day_offset = "day", 0  # "will it rain in Paris?" → today's forecast
            else:
                ws.when = "now"
        if ws.focus is None and follow_up and last:
            ws.focus = last.focus
        return ws

    def _dispatch(self, intents, wslots, nslots, units, trace) -> list[AgentResult]:
        jobs = {}
        with ThreadPoolExecutor(max_workers=2) as pool:
            if "weather" in intents:
                trace.append(
                    f"orchestrator: route → weather-agent (locations={wslots.locations}, "
                    f"when={wslots.describe_when()}, focus={wslots.focus})"
                )
                jobs["weather"] = pool.submit(self.weather_agent.run, wslots, units)
            if "news" in intents:
                trace.append(f"orchestrator: route → news-agent (topic={nslots.topic!r})")
                jobs["news"] = pool.submit(self.news_agent.run, nslots, 0)
            parts: list[AgentResult] = []
            for name in intents:  # keep the order the user asked in
                try:
                    res = jobs[name].result()
                except Exception as exc:  # noqa: BLE001
                    res = AgentResult(name, "error", False, f"⚠️ The {name} service failed unexpectedly.", error=repr(exc))
                parts.extend(res if isinstance(res, list) else [res])
        return parts

    @staticmethod
    def _reply(intent: str, text: str, trace: list[str]) -> dict[str, Any]:
        return {"intent": intent, "text": text, "parts": [], "trace": trace}
