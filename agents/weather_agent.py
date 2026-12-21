"""Weather agent: talks to the Open-Meteo MCP server and writes the answer."""
from __future__ import annotations

from datetime import date
from typing import Any

from agents.base import AgentResult
from agents.cache import TTLCache
from agents.intent import WEEKDAYS, WeatherSlots
from agents.mcp_client import MCPClientManager, MCPConnectionError, MCPToolError, TimedCall
from mcp_config.providers import open_meteo

CACHE_TTL = 600  # 10 minutes: Open-Meteo updates current data every 15 min


def _fmt(v: Any, unit: str = "", digits: int = 0) -> str:
    if v is None:
        return "n/a"
    if isinstance(v, (int, float)):
        return f"{round(v, digits) + 0.0:.{digits}f}{unit}"  # +0.0 avoids "-0"
    return f"{v}{unit}"


def _day_label(d: dict[str, Any], offset: int) -> str:
    dt = date.fromisoformat(d["date"])
    nice = dt.strftime("%a %d %b")
    return {0: f"Today ({nice})", 1: f"Tomorrow ({nice})"}.get(offset, nice)


class WeatherAgent:
    name = "weather-agent"
    server = "weather"

    def __init__(self, mcp: MCPClientManager, cache: TTLCache):
        self.mcp = mcp
        self.cache = cache

    # -------------------------------------------------------------- data access
    def _fetch(self, location: str, days: int, units: str, trace: list[str]) -> tuple[dict[str, Any], bool]:
        args = {"location": location, "days": days, "units": units}
        key = TTLCache.key("weather", args)
        cached = self.cache.get(key)
        if cached is not None:
            trace.append(f"{self.name}: cache hit for get_weather({location!r})")
            return cached, False

        fallback = False
        try:
            with TimedCall() as t:
                data = self.mcp.call_tool(self.server, "get_weather", args)
            trace.append(f"{self.name} → MCP[{self.server}].get_weather({location!r}, days={days}) in {t.seconds:.2f}s")
        except MCPToolError:
            raise
        except MCPConnectionError as exc:
            trace.append(f"{self.name}: MCP server unavailable ({exc}) → fallback: direct Open-Meteo HTTP call")
            try:
                data = open_meteo.get_weather(location, days, units)
            except open_meteo.WeatherError as werr:
                raise MCPToolError(str(werr)) from werr
            fallback = True
        self.cache.set(key, data, CACHE_TTL)
        return data, fallback

    # -------------------------------------------------------------- public
    def run(self, slots: WeatherSlots, units: str = "celsius") -> list[AgentResult]:
        results = []
        days = 7
        if slots.when == "day" and slots.day_offset is not None:
            days = max(days, slots.day_offset + 1)
        if slots.when == "range" and slots.range_days:
            days = max(days, slots.range_days)
        if days > open_meteo.MAX_FORECAST_DAYS:
            return [
                AgentResult(
                    self.name, "error", False,
                    f"Open-Meteo forecasts only {open_meteo.MAX_FORECAST_DAYS} days ahead — please ask about a nearer date.",
                    error="out_of_range",
                )
            ]

        for loc in slots.locations[:4]:
            trace: list[str] = []
            try:
                data, fallback = self._fetch(loc, days, units, trace)
                text, view = self._compose(data, slots)
                results.append(
                    AgentResult(self.name, "weather", True, text, data=view, fallback_used=fallback, trace=trace)
                )
            except MCPToolError as exc:
                results.append(AgentResult(self.name, "error", False, f"⚠️ Weather for **{loc}**: {exc}", error=str(exc), trace=trace))
            except Exception as exc:  # noqa: BLE001 - never crash the UI
                results.append(
                    AgentResult(self.name, "error", False,
                                f"⚠️ Sorry, weather data for **{loc}** is unavailable right now.",
                                error=repr(exc), trace=trace + [f"{self.name}: unexpected error {exc!r}"])
                )
        return results

    # -------------------------------------------------------------- answer writing
    def _select_days(self, daily: list[dict[str, Any]], slots: WeatherSlots) -> tuple[list[dict[str, Any]], int]:
        if slots.when == "day":
            if slots.weekday is not None:
                for i, d in enumerate(daily):
                    if date.fromisoformat(d["date"]).weekday() == slots.weekday:
                        return [d], i
                return [], 0
            off = slots.day_offset or 0
            return (daily[off : off + 1], off)
        if slots.when == "range":
            if slots.weekend:
                return [d for d in daily if date.fromisoformat(d["date"]).weekday() >= 5][:2], 0
            return daily[: slots.range_days or 7], 0
        return daily[:1], 0

    def _compose(self, data: dict[str, Any], slots: WeatherSlots) -> tuple[str, dict[str, Any]]:
        u = data["units"]
        t, w, p = u["temperature"], u["wind"], u["precipitation"]
        place = data["location"]["display_name"]
        cur = data["current"]
        when = slots.when or "now"
        days, offset = self._select_days(data["daily"], slots)
        view = {
            "location": data["location"],
            "units": u,
            "mode": when,
            "focus": slots.focus,
            "current": cur,
            "days": days,
            "label": slots.describe_when() if slots.when else "now",
        }

        if when == "now":
            today = data["daily"][0] if data["daily"] else {}
            text = (
                f"**{place}** right now: {cur['icon']} {cur['description']}, **{_fmt(cur['temperature'], t, 1)}** "
                f"(feels like {_fmt(cur['feels_like'], t)}), humidity {_fmt(cur['humidity'], '%')}, "
                f"wind {_fmt(cur['wind_speed'], ' ' + w)}."
            )
            if today:
                text += (
                    f" Today: {_fmt(today['temp_min'], t)} to {_fmt(today['temp_max'], t)}, "
                    f"{_fmt(today['precipitation_probability'], '%')} chance of precipitation."
                )
            return text, view

        if not days:
            return f"I don't have forecast data for {slots.describe_when()} in **{place}**.", view

        if when == "day":
            d = days[0]
            label = _day_label(d, offset)
            summary = (
                f"{d['icon']} {d['description']}, {_fmt(d['temp_min'], t)} to {_fmt(d['temp_max'], t)}, "
                f"{_fmt(d['precipitation_probability'], '%')} chance of precipitation "
                f"({_fmt(d['precipitation_sum'], ' ' + p, 1)}), wind up to {_fmt(d['wind_speed_max'], ' ' + w)}."
            )
            return f"{self._verdict(d, slots.focus, t, w, p)}**{label}** in **{place}**: {summary}", view

        # range
        if slots.focus == "snow":
            snowy = [d for d in days if d.get("is_snow") or (d.get("snowfall_sum") or 0) > 0]
            names = ", ".join(date.fromisoformat(d["date"]).strftime("%a") for d in snowy)
            verdict = f"❄️ **Snow expected on {names}.** " if snowy else "**No snow expected.** "
            return verdict + f"**{place}**, {slots.describe_when()}: see the forecast below.", view
        rainy = [d for d in days if (d.get("precipitation_probability") or 0) >= 50]
        hi = max((d["temp_max"] for d in days if d["temp_max"] is not None), default=None)
        lo = min((d["temp_min"] for d in days if d["temp_min"] is not None), default=None)
        text = (
            f"**{place}**, {slots.describe_when()}: temperatures between {_fmt(lo, t)} and {_fmt(hi, t)}. "
        )
        if rainy:
            names = ", ".join(date.fromisoformat(d["date"]).strftime("%a") for d in rainy)
            text += f"Rain is likely on {names}."
        else:
            text += "No day with a high chance of rain."
        return text, view

    @staticmethod
    def _verdict(d: dict[str, Any], focus: str | None, t: str, w: str, p: str) -> str:
        prob = d.get("precipitation_probability") or 0
        amount = d.get("precipitation_sum") or 0
        if focus == "rain":
            if prob >= 60 or (amount >= 1 and not d.get("is_snow")):
                return "☔ **Yes — rain is likely.** "
            if prob >= 30 or amount > 0:
                return "🌂 **Possibly — there's some chance of rain.** "
            return "🙂 **Rain is unlikely.** "
        if focus == "snow":
            if d.get("is_snow") or (d.get("snowfall_sum") or 0) > 0:
                return f"❄️ **Yes — snow is expected** ({_fmt(d.get('snowfall_sum'), ' in' if p == 'in' else ' cm', 1)}). "
            return "**No snow is expected.** "
        if focus == "sun":
            code = d.get("weather_code") or 0
            return "☀️ **Yes, mostly sunny.** " if code <= 2 else "☁️ **Not really sunny.** "
        if focus == "wind":
            return f"💨 **Max wind {_fmt(d.get('wind_speed_max'), ' ' + w)}.** "
        if focus == "temperature":
            return f"🌡️ **High {_fmt(d.get('temp_max'), t)}, low {_fmt(d.get('temp_min'), t)}.** "
        return ""


__all__ = ["WeatherAgent", "WEEKDAYS"]
