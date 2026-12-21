"""Streamlit UI for the multi-agent Weather & News assistant.

Run:  streamlit run app.py
"""
from __future__ import annotations

from datetime import date, datetime, timezone
from typing import Any

import streamlit as st

from agents.cache import TTLCache
from agents.mcp_client import MCPClientManager
from agents.orchestrator import Orchestrator

st.set_page_config(page_title="Weather & News Assistant", page_icon="🌦️", layout="centered")

EXAMPLES = [
    "What's the weather in London?",
    "Will it rain tomorrow in New York?",
    "7-day forecast for Tokyo",
    "What are the latest headlines?",
    "News about artificial intelligence",
    "Weather in Paris and the latest tech news",
]


# ------------------------------------------------------------------ shared resources
@st.cache_resource(show_spinner="Starting MCP servers…")
def get_mcp() -> MCPClientManager:
    return MCPClientManager()


@st.cache_resource
def get_cache() -> TTLCache:
    return TTLCache()


def get_orchestrator() -> Orchestrator:
    if "orchestrator" not in st.session_state:
        st.session_state.orchestrator = Orchestrator(get_mcp(), get_cache())
    return st.session_state.orchestrator


# ------------------------------------------------------------------ rendering helpers
def time_ago(iso: str | None) -> str:
    if not iso:
        return ""
    try:
        dt = datetime.fromisoformat(iso)
    except ValueError:
        return ""
    mins = int((datetime.now(timezone.utc) - dt).total_seconds() // 60)
    if mins < 1:
        return "just now"
    if mins < 60:
        return f"{mins} min ago"
    if mins < 60 * 24:
        return f"{mins // 60} h ago"
    return f"{mins // (60 * 24)} d ago"


def _n(v: Any, digits: int = 0) -> str:
    return "–" if v is None else f"{round(v, digits) + 0.0:.{digits}f}"  # +0.0 avoids "-0"


def render_weather(part: dict[str, Any]) -> None:
    data = part["data"]
    u, cur, loc = data["units"], data["current"], data["location"]
    t, w = u["temperature"], u["wind"]
    st.markdown(part["text"])
    with st.container(border=True):
        st.caption(f"📍 {loc['display_name']} · {loc['latitude']:.2f}, {loc['longitude']:.2f} · Open-Meteo")
        if data["mode"] == "now":
            c1, c2, c3, c4 = st.columns(4)
            c1.metric(f"{cur['icon']} Temperature", f"{_n(cur['temperature'], 1)}{t}", cur["description"], delta_color="off")
            c2.metric("Feels like", f"{_n(cur['feels_like'])}{t}")
            c3.metric("Humidity", f"{_n(cur['humidity'])}%")
            c4.metric("Wind", f"{_n(cur['wind_speed'])} {w}")
        elif data["mode"] == "day" and data["days"]:
            d = data["days"][0]
            st.markdown(f"**{date.fromisoformat(d['date']).strftime('%A, %d %B')}** — {d['icon']} {d['description']}")
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("High", f"{_n(d['temp_max'])}{t}")
            c2.metric("Low", f"{_n(d['temp_min'])}{t}")
            c3.metric("Precip. chance", f"{_n(d['precipitation_probability'])}%")
            c4.metric("Max wind", f"{_n(d['wind_speed_max'])} {w}")
        if data["mode"] == "range":
            rows = [
                {
                    "Day": date.fromisoformat(d["date"]).strftime("%a %d %b"),
                    "": d["icon"],
                    "Conditions": d["description"],
                    f"High {t}": d["temp_max"],
                    f"Low {t}": d["temp_min"],
                    "Precip %": d["precipitation_probability"],
                    f"Precip {u['precipitation']}": d["precipitation_sum"],
                    f"Wind {w}": d["wind_speed_max"],
                }
                for d in data["days"]
            ]
            st.dataframe(rows, hide_index=True, width="stretch")
    if part.get("fallback_used"):
        st.caption("⚠️ MCP server was unavailable — answered via direct Open-Meteo fallback.")


def render_news(part: dict[str, Any]) -> None:
    st.markdown(part["text"])
    for a in part["data"].get("articles", []):
        with st.container(border=True):
            st.markdown(f"**[{a['title']}]({a['url']})**")
            meta = " · ".join(x for x in [a.get("source"), time_ago(a.get("published"))] if x)
            if meta:
                st.caption(meta)
            if a.get("summary"):
                st.write(a["summary"])
    if part.get("fallback_used"):
        st.caption("⚠️ MCP server was unavailable — answered via direct feed fallback.")


def render_response(resp: dict[str, Any], show_trace: bool) -> None:
    if resp.get("text"):
        st.markdown(resp["text"])
    for part in resp.get("parts", []):
        if part["kind"] == "weather":
            render_weather(part)
        elif part["kind"] == "news":
            render_news(part)
        else:
            st.warning(part["text"])
    if show_trace and resp.get("trace"):
        with st.expander(f"🔎 Agent trace — intent: {resp.get('intent')}"):
            st.code("\n".join(resp["trace"]), language="text")


# ------------------------------------------------------------------ sidebar
if "messages" not in st.session_state:
    st.session_state.messages = []

with st.sidebar:
    st.header("⚙️ Settings")
    units = st.radio("Units", ["celsius", "fahrenheit"], format_func=str.capitalize, horizontal=True)
    show_trace = st.toggle("Show agent trace", value=True)

    st.header("💡 Examples")
    for ex in EXAMPLES:
        if st.button(ex, width="stretch"):
            st.session_state.queued = ex

    st.header("🔌 MCP servers")
    if st.button("Check server status", width="stretch") or "server_status" not in st.session_state:
        with st.spinner("Connecting…"):
            st.session_state.server_status = get_mcp().status()
    for name, info in st.session_state.server_status.items():
        if info["ok"]:
            st.success(f"**{name}** — tools: {', '.join(info['tools'])}", icon="✅")
        else:
            st.error(f"**{name}** unavailable (fallback active): {info['error']}", icon="❌")

    if st.button("🗑️ Clear conversation", width="stretch"):
        st.session_state.messages = []
        get_orchestrator().reset()
        st.rerun()

# ------------------------------------------------------------------ chat
st.title("🌦️ Weather & 📰 News Assistant")
st.caption("Multi-agent orchestrator · MCP servers for Open-Meteo weather and keyless news · no API keys")

if not st.session_state.messages:
    with st.chat_message("assistant"):
        st.markdown(
            "Hi! Ask me about the **weather** anywhere or the **latest news** — or both at once. "
            "Follow-up questions like *“what about tomorrow?”* or *“more”* work too."
        )

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        if msg["role"] == "user":
            st.markdown(msg["content"])
        else:
            render_response(msg["content"], show_trace)

prompt = st.chat_input("Ask about weather or news…")
if not prompt and st.session_state.get("queued"):
    prompt = st.session_state.pop("queued")

if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
    with st.chat_message("assistant"):
        with st.spinner("Routing your question to the agents…"):
            try:
                resp = get_orchestrator().handle(prompt, units=units)
            except Exception as exc:  # noqa: BLE001 - last-resort guard
                resp = {"intent": "error", "text": f"⚠️ Something went wrong: {exc}", "parts": [], "trace": []}
        render_response(resp, show_trace)
    st.session_state.messages.append({"role": "assistant", "content": resp})
