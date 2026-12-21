# 🌦️ Weather & 📰 News Assistant: a multi-agent Streamlit app with MCP

A Python/Streamlit chat app that answers questions about **current weather and forecasts** and the **latest news**.
A custom **agent orchestrator** works out what each question asks for, sends it to specialised agents, and those
agents get their data from **MCP (Model Context Protocol) servers**. **No API keys are needed.**

![architecture](https://img.shields.io/badge/MCP-stdio-blue) ![python](https://img.shields.io/badge/python-3.10%2B-green)

---

## Features

| Requirement | How it is covered |
|---|---|
| Weather from Open-Meteo | `mcp_config/weather_server.py` MCP server: geocoding, current conditions, 1–16 day forecast |
| Latest news, no key | `mcp_config/news_server.py` MCP server: top headlines + topic search |
| Agent orchestration | `agents/orchestrator.py` parses intent (weather / news / both), routes, runs agents **in parallel**, aggregates |
| Conversational context | follow-ups (*“what about tomorrow?”*, *“and in Madrid?”*, *“will it snow there?”*, *“more”*), clarification questions |
| Error handling & fallback | timeouts, auto-reconnect, MCP-down → direct HTTP fallback, news feed fallback chain, friendly messages |
| Streamlit UI | chat interface, weather metric cards and forecast table, news cards with headline/source/age/summary |
| Caching (optional) | TTL cache: weather 10 min, news 5 min |
| Transparency | “Agent trace” expander shows the parsed intent, routing, MCP calls, timings, cache hits and fallbacks |

## Quick start

```bash
# 1. create a virtual environment (Python 3.10+)
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

# 2. install dependencies
pip install -r requirements.txt

# 3. run
streamlit run app.py
```

Open http://localhost:8501. The MCP servers are started automatically as child processes the first time they are needed,
so there is nothing else to run. You don't need any `.env` file or API keys.

Run the tests: `python -m pytest -q` (21 tests; one of them calls Open-Meteo, so it needs internet access).

## Usage examples

| You type | What happens |
|---|---|
| `What's the weather in London?` | current conditions + today's range |
| `Will it rain tomorrow in New York?` | yes / possibly / unlikely verdict from precipitation probability and amount |
| `7-day forecast for Tokyo` · `forecast for the next 5 days in Paris` | forecast table |
| `Will it snow in Oslo this weekend?` | Saturday + Sunday, snow verdict |
| `Compare weather in Paris and Rome` | two weather cards |
| `forecast for Paris, Texas` | the country/region qualifier picks the right Paris |
| `What are the latest headlines?` | top headlines (BBC) |
| `News about artificial intelligence` · `latest tech news` · `what's happening in Ukraine` | topic search |
| `Weather in Berlin and the latest news about AI` | **both** agents run in parallel |
| `What about Friday?` → `And in Madrid?` | follow-ups keep the location / day / focus from earlier turns |
| `more` | next page of the previous news results |
| `What's the weather like?` → `Lisbon` | the assistant asks which city, then uses your answer |
| `weather in Xqzzyville` | friendly “couldn't find a place” message |

The sidebar lets you switch between **Celsius and Fahrenheit**, turn the agent trace on or off, click example questions,
check MCP server health and clear the conversation.

## Architecture

```
┌──────────────────────────── Streamlit (app.py) ────────────────────────────┐
│  chat_input ─► Orchestrator.handle(message, units) ─► render cards + trace │
└───────────────────────────────────┬────────────────────────────────────────┘
                                    │
                    ┌───────────────▼────────────────┐
                    │     Orchestrator (agents/)     │
                    │ 1. intent.parse()  rule-based  │  intents + slots: locations, day,
                    │ 2. resolve with context        │  range, focus (rain/snow…), topic
                    │ 3. route ► agents (parallel)   │
                    │ 4. aggregate ► response+trace  │
                    └───────┬────────────────┬───────┘
                            │                │
                 ┌──────────▼─────┐   ┌──────▼─────────┐
                 │ WeatherAgent   │   │ NewsAgent      │   TTL cache in front of both
                 └──────┬─────────┘   └──────┬─────────┘
                        │ MCPClientManager (persistent stdio sessions,
                        │ background asyncio loop, timeouts, reconnect)
              ┌─────────▼──────────┐   ┌─────▼────────────────────┐
              │ MCP server weather │   │ MCP server news          │
              │ search_location    │   │ get_top_headlines        │
              │ get_weather        │   │ search_news              │
              │ get_current_weather│   │                          │
              └─────────┬──────────┘   └─────┬────────────────────┘
                        ▼                    ▼
           Open-Meteo geocoding +     BBC RSS ─► Google News RSS (headlines)
           forecast API (no key)      Bing News RSS ─► Google News RSS (search)
                                      [TheNews API first if THENEWS_API_TOKEN set]
```

**Request flow.** `agents/intent.py` splits the message into clauses (on *and / also / plus / ;*), labels each clause
weather or news by keywords, and fills slots: places (after *in/for/at/near* or as bare words, e.g. *“london
weather”*, including several places), time (*now, today, tomorrow, day after tomorrow, in N days, weekday names,
weekend, next N days, this week*), focus (*rain, snow, wind, sun, temperature*) and news topic.
`agents/orchestrator.py` then combines this with the `ConversationContext`. A message with no intent keywords counts as
a follow-up and takes the previous intent; a missing place or day is filled from the last turn; *“there”* means the
last place. If there is still no place, the orchestrator asks for one and remembers the pending question. Weather and
news agents run at the same time in a thread pool. Results come back as `AgentResult` objects, which the UI draws as
cards.

**Why MCP sessions run in a background thread.** Streamlit re-runs the script on every interaction. To avoid starting a
new server process for every question, `MCPClientManager` keeps one long-lived stdio `ClientSession` per server inside a
dedicated asyncio event-loop thread, and exposes a simple synchronous `call_tool()`. It is created once with
`st.cache_resource`.

### MCP servers

They are configured in `mcp_config/servers.json`, in the same `mcpServers` format that Claude Desktop and other MCP
clients use. `"command": "python"` is replaced at runtime by the app's own interpreter, so the virtual environment is
used.

You can test each server on its own with the MCP Inspector:

```bash
npx @modelcontextprotocol/inspector python mcp_config/weather_server.py
npx @modelcontextprotocol/inspector python mcp_config/news_server.py
```

You can also plug them into any MCP client (Claude Desktop, IDEs) with the same `servers.json` entries.

### Error handling & fallbacks

| Failure | Behaviour |
|---|---|
| Unknown place, forecast > 16 days, empty search | the tool returns an MCP error, which is shown as a friendly warning |
| MCP server process won't start, crashes or times out | one automatic reconnect; if that fails, the agent calls the provider library directly (**fallback**) and marks the answer and the trace |
| A news feed is down or returns nothing | next feed in the chain (BBC → Google News; Bing → Google News) |
| Open-Meteo or every feed is down | clear “service unavailable” message; the rest of the answer (e.g. the other agent) is still shown |
| Unexpected exception | caught per agent and in the UI; the app never crashes |

## Project structure

```
project/
├── app.py                       # Streamlit UI
├── agents/
│   ├── intent.py                # rule-based NLU: intents, slots, clause splitting
│   ├── orchestrator.py          # routing, context, parallel dispatch, aggregation
│   ├── weather_agent.py         # calls weather MCP, writes the answer (rain/snow verdicts…)
│   ├── news_agent.py            # calls news MCP, pagination ("more")
│   ├── mcp_client.py            # persistent MCP stdio client manager
│   ├── cache.py                 # TTL cache
│   └── base.py                  # AgentResult
├── mcp_config/
│   ├── servers.json             # MCP server configuration
│   ├── weather_server.py        # MCP server: Open-Meteo
│   ├── news_server.py           # MCP server: keyless news
│   └── providers/
│       ├── open_meteo.py        # Open-Meteo HTTP client (also used for fallback)
│       └── news_feeds.py        # RSS / TheNews clients with fallback chain
├── tests/                       # pytest: parser, orchestrator, MCP-down fallback
├── requirements.txt
├── video_link.txt
└── README.md
```

## Assumptions & limitations

- **News source.** The task suggests TheNews API, GNews or NewsAPI with no key. In practice all three reject keyless
  requests (checked: TheNews `401`, GNews `400`, NewsAPI `401 apiKeyMissing`). To keep the *no API keys* requirement,
  the news MCP server uses free public RSS feeds: **BBC News** for top headlines and **Bing News RSS** for topic
  search, with **Google News RSS** as the fallback for both. TheNews API is still wired in as an *optional* first
  source: set `THENEWS_API_TOKEN` and it is used automatically (free tier: 3 articles per request).
- **Open-Meteo MCP server.** The weather MCP server is written in Python on top of the official `mcp` SDK
  (FastMCP / MCPServer) and calls the Open-Meteo API, so you don't need Node.js. Any other Open-Meteo MCP server can
  be used instead by editing `servers.json`, as long as its tool names match.
- **No LLM.** Intent detection is rule-based, so the app needs no keys and gives the same answer every time. It works
  well for the supported question styles but is not a general language model: unusual phrasing or misspelled
  cities may be misread, and the trace shows how the message was parsed. English only. Plugging in an LLM router (e.g.
  LangChain tool-calling over the same MCP tools) would be a natural next step.
- When you give no time, the default is *now*. A rain, snow, sun or wind question with no time means *today*.
- Weather times are local to the place asked about (`timezone=auto`). *“Friday”* means the next Friday in the forecast,
  counting today.
- RSS summaries depend on the feed: Google News items have no real summary, so only the headline is shown for them.
- The cache is in memory, per server process. Conversation context is per browser session.
- `mcp` 2.x needs Python 3.11+. On Python 3.10, pip installs `mcp` 1.x, and the servers and client support both
  APIs.
