"""Synchronous facade over persistent MCP stdio sessions.

Streamlit runs the script synchronously and re-runs it on every interaction,
so the MCP sessions live in a dedicated background asyncio loop thread and
stay open between reruns. Each server is started lazily, reconnected
automatically if its process dies, and every call has a timeout.
"""
from __future__ import annotations

import asyncio
import concurrent.futures
import json
import os
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = PROJECT_ROOT / "mcp_config" / "servers.json"


class MCPError(Exception):
    """Base class for MCP failures."""


class MCPConnectionError(MCPError):
    """Server could not be started / reached, or timed out. Fallback is appropriate."""


class MCPToolError(MCPError):
    """The tool ran and reported an error (e.g. unknown city). Message is user-facing."""


@dataclass
class ServerConfig:
    name: str
    command: str
    args: list[str]
    env: dict[str, str] = field(default_factory=dict)
    timeout: float = 20.0
    description: str = ""


def load_config(path: Path | str = DEFAULT_CONFIG) -> dict[str, ServerConfig]:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    servers = {}
    for name, cfg in raw.get("mcpServers", {}).items():
        command = cfg["command"]
        if command in ("python", "python3", "${PYTHON}"):
            command = sys.executable  # use the same interpreter / venv as the app
        args = [str(PROJECT_ROOT / a) if a.endswith(".py") else a for a in cfg.get("args", [])]
        servers[name] = ServerConfig(
            name=name,
            command=command,
            args=args,
            env=cfg.get("env", {}),
            timeout=float(cfg.get("timeout_seconds", 20)),
            description=cfg.get("description", ""),
        )
    return servers


class _Connection:
    """One long-lived stdio session, owned by a single asyncio task."""

    def __init__(self, cfg: ServerConfig):
        self.cfg = cfg
        self.session: ClientSession | None = None
        self.tools: list[str] = []
        self.error: str | None = None
        self._ready = asyncio.Event()
        self._stop = asyncio.Event()
        self._task: asyncio.Task | None = None

    async def start(self, timeout: float) -> None:
        params = StdioServerParameters(
            command=self.cfg.command,
            args=self.cfg.args,
            env={**os.environ, "PYTHONIOENCODING": "utf-8", **self.cfg.env},
            cwd=str(PROJECT_ROOT),
        )
        self._task = asyncio.create_task(self._run(params))
        try:
            await asyncio.wait_for(self._ready.wait(), timeout)
        except asyncio.TimeoutError:
            self.error = f"server '{self.cfg.name}' did not start within {timeout:.0f}s"
            await self.close()
        if self.session is None:
            raise MCPConnectionError(self.error or f"server '{self.cfg.name}' failed to start")

    async def _run(self, params: StdioServerParameters) -> None:
        try:
            with open(os.devnull, "w") as devnull:  # keep server logs out of the UI console
                async with stdio_client(params, errlog=devnull) as (read, write):
                    async with ClientSession(read, write) as session:
                        await session.initialize()
                        listed = await session.list_tools()
                        self.tools = [t.name for t in listed.tools]
                        self.session = session
                        self._ready.set()
                        await self._stop.wait()
        except BaseException as exc:  # noqa: BLE001 - includes ExceptionGroup / CancelledError
            self.error = f"{exc.__class__.__name__}: {exc}"
        finally:
            self.session = None
            self._ready.set()

    @property
    def alive(self) -> bool:
        return self.session is not None and self._task is not None and not self._task.done()

    async def close(self) -> None:
        self._stop.set()
        if self._task and not self._task.done():
            try:
                await asyncio.wait_for(self._task, 5)
            except (asyncio.TimeoutError, Exception):  # noqa: BLE001
                self._task.cancel()


class MCPClientManager:
    """Thread-safe, synchronous access to all configured MCP servers."""

    def __init__(self, config_path: Path | str = DEFAULT_CONFIG):
        self.configs = load_config(config_path)
        self._conns: dict[str, _Connection] = {}
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._loop.run_forever, name="mcp-loop", daemon=True)
        self._thread.start()
        self._locks: dict[str, asyncio.Lock] = {}

    # ------------------------------------------------------------ public API
    def call_tool(self, server: str, tool: str, arguments: dict[str, Any] | None = None) -> Any:
        cfg = self._cfg(server)
        fut = asyncio.run_coroutine_threadsafe(self._call(server, tool, arguments or {}), self._loop)
        try:
            return fut.result(timeout=cfg.timeout * 2 + 15)
        except concurrent.futures.TimeoutError as exc:
            fut.cancel()
            raise MCPConnectionError(f"MCP server '{server}' timed out") from exc

    def status(self) -> dict[str, dict[str, Any]]:
        """Connect (if needed) to every server and report its health and tools."""
        out = {}
        for name, cfg in self.configs.items():
            try:
                fut = asyncio.run_coroutine_threadsafe(self._ensure(name), self._loop)
                conn = fut.result(timeout=cfg.timeout + 15)
                out[name] = {"ok": True, "tools": conn.tools, "description": cfg.description}
            except Exception as exc:  # noqa: BLE001
                out[name] = {"ok": False, "error": str(exc), "description": cfg.description}
        return out

    def shutdown(self) -> None:
        async def _close_all():
            for c in list(self._conns.values()):
                await c.close()

        try:
            asyncio.run_coroutine_threadsafe(_close_all(), self._loop).result(timeout=10)
        finally:
            self._loop.call_soon_threadsafe(self._loop.stop)

    # ------------------------------------------------------------ internals
    def _cfg(self, server: str) -> ServerConfig:
        if server not in self.configs:
            raise MCPConnectionError(f"MCP server '{server}' is not configured")
        return self.configs[server]

    async def _ensure(self, server: str) -> _Connection:
        lock = self._locks.setdefault(server, asyncio.Lock())
        async with lock:
            conn = self._conns.get(server)
            if conn is not None and conn.alive:
                return conn
            if conn is not None:
                await conn.close()
            conn = _Connection(self._cfg(server))
            await conn.start(self._cfg(server).timeout)
            self._conns[server] = conn
            return conn

    async def _call(self, server: str, tool: str, arguments: dict[str, Any]) -> Any:
        cfg = self._cfg(server)
        last_exc: Exception | None = None
        for attempt in range(2):  # one automatic reconnect
            conn = await self._ensure(server)
            try:
                result = await asyncio.wait_for(conn.session.call_tool(tool, arguments), cfg.timeout)
            except asyncio.TimeoutError as exc:
                raise MCPConnectionError(f"tool '{tool}' on '{server}' timed out after {cfg.timeout:.0f}s") from exc
            except Exception as exc:  # noqa: BLE001 - broken pipe, closed stream, ...
                last_exc = exc
                await conn.close()
                self._conns.pop(server, None)
                continue
            return self._decode(result, server, tool)
        raise MCPConnectionError(f"lost connection to MCP server '{server}': {last_exc}")

    @staticmethod
    def _decode(result: Any, server: str, tool: str) -> Any:
        texts = [c.text for c in (result.content or []) if getattr(c, "type", "") == "text"]
        is_error = getattr(result, "is_error", None)  # mcp 2.x
        if is_error is None:
            is_error = getattr(result, "isError", False)  # mcp 1.x
        if is_error:
            msg = " ".join(texts) or f"tool '{tool}' failed"
            # FastMCP prefixes "Error executing tool x: "
            if ": " in msg and msg.lower().startswith("error executing tool"):
                msg = msg.split(": ", 1)[1]
            raise MCPToolError(msg)
        structured = getattr(result, "structured_content", None) or getattr(result, "structuredContent", None)
        if structured:
            if set(structured) == {"result"}:
                return structured["result"]
            return structured
        if texts:
            try:
                return json.loads(texts[0])
            except json.JSONDecodeError:
                return texts[0]
        return None


class TimedCall:
    """Small helper to measure latency for the agent trace."""

    def __enter__(self):
        self.start = time.perf_counter()
        return self

    def __exit__(self, *exc):
        self.seconds = time.perf_counter() - self.start
        return False
