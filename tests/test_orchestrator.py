"""Orchestrator tests with fake agents (offline) plus an MCP-down fallback test (online)."""
import json
import socket

import pytest

from agents.mcp_client import MCPClientManager
from agents.orchestrator import Orchestrator


class FakeMCP:
    """Records calls and returns canned data instead of talking to MCP servers."""

    def __init__(self):
        self.calls = []

    def call_tool(self, server, tool, args):
        self.calls.append((server, tool, args))
        if server == "weather":
            day = {"date": "2026-12-22", "weather_code": 61, "description": "Slight rain", "icon": "🌦️",
                   "temp_max": 9, "temp_min": 3, "precipitation_sum": 4.0, "precipitation_probability": 80,
                   "snowfall_sum": 0, "wind_speed_max": 20, "is_rain": True, "is_snow": False}
            return {"location": {"name": args["location"], "display_name": args["location"],
                                 "latitude": 0, "longitude": 0},
                    "units": {"temperature": "°C", "wind": "km/h", "precipitation": "mm"},
                    "current": {"temperature": 5, "feels_like": 3, "humidity": 80, "wind_speed": 10,
                                "description": "Overcast", "icon": "☁️"},
                    "daily": [dict(day, date="2026-12-21"), day] + [dict(day, date=f"2026-12-{23 + i}") for i in range(5)]}
        arts = [{"title": f"Story {i}", "summary": "", "url": "http://x", "source": "S", "published": None}
                for i in range(12)]
        return {"provider": "Fake", "articles": arts}


@pytest.fixture
def orch():
    return Orchestrator(FakeMCP())


def test_routing_and_context(orch):
    r = orch.handle("Will it rain tomorrow in Berlin?")
    assert r["intent"] == "weather" and "Yes" in r["parts"][0]["text"]
    r = orch.handle("And in Paris?")
    assert r["intent"] == "weather (follow-up)"
    assert orch.weather_agent.mcp.calls[-1][2]["location"] == "Paris"
    assert "Tomorrow" in r["parts"][0]["text"]  # time inherited


def test_both_runs_two_agents(orch):
    r = orch.handle("Weather in Rome and news about football")
    assert r["intent"] == "both" and [p["kind"] for p in r["parts"]] == ["weather", "news"]


def test_clarification_flow(orch):
    r = orch.handle("What's the weather like?")
    assert r["intent"] == "clarify"
    r = orch.handle("Lisbon")
    assert r["parts"][0]["kind"] == "weather"


def test_more_pagination(orch):
    orch.handle("latest headlines")
    r = orch.handle("more")
    assert r["parts"][0]["data"]["offset"] == 5


def _online():
    try:
        socket.create_connection(("api.open-meteo.com", 443), timeout=3).close()
        return True
    except OSError:
        return False


@pytest.mark.skipif(not _online(), reason="needs internet")
def test_fallback_when_mcp_server_missing(tmp_path):
    cfg = tmp_path / "servers.json"
    cfg.write_text(json.dumps({"mcpServers": {
        "weather": {"command": "python", "args": ["does_not_exist.py"], "timeout_seconds": 5},
        "news": {"command": "python", "args": ["does_not_exist.py"], "timeout_seconds": 5}}}))
    mgr = MCPClientManager(cfg)
    try:
        r = Orchestrator(mgr).handle("weather in Vienna")
        part = r["parts"][0]
        assert part["kind"] == "weather" and part["fallback_used"]
        assert any("fallback" in t for t in r["trace"])
    finally:
        mgr.shutdown()
