"""Keyless news providers used by the news MCP server.

TheNews API, GNews and NewsAPI all reject requests without a key
(checked: HTTP 401 / 400), so the default sources are public RSS feeds:

  * Top headlines : BBC News RSS            -> fallback: Google News RSS
  * Topic search  : Bing News RSS search    -> fallback: Google News RSS search

If the environment variable THENEWS_API_TOKEN is set, TheNews API is
tried first. It is never required.
"""
from __future__ import annotations

import html
import os
import re
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Any, Callable
from urllib.parse import parse_qs, quote_plus, urlparse

import httpx

TIMEOUT = httpx.Timeout(10.0, connect=5.0)
HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; WeatherNewsAssistant/1.0)"}

BBC_TOP = "https://feeds.bbci.co.uk/news/rss.xml"
GOOGLE_TOP = "https://news.google.com/rss?hl=en-US&gl=US&ceid=US:en"
GOOGLE_SEARCH = "https://news.google.com/rss/search?q={q}&hl=en-US&gl=US&ceid=US:en"
BING_SEARCH = "https://www.bing.com/news/search?q={q}&format=rss&setlang=en-US&cc=US"
THENEWS_TOP = "https://api.thenewsapi.com/v1/news/top"
THENEWS_ALL = "https://api.thenewsapi.com/v1/news/all"

_TAG_RE = re.compile(r"<[^>]+>")
_WS_RE = re.compile(r"\s+")


class NewsError(Exception):
    """All news sources failed."""


# ---------------------------------------------------------------- helpers
def _clean(text: str | None) -> str:
    if not text:
        return ""
    text = html.unescape(_TAG_RE.sub(" ", html.unescape(text)))
    return _WS_RE.sub(" ", text).strip()


def _iso(date_text: str | None) -> str | None:
    if not date_text:
        return None
    try:
        dt = parsedate_to_datetime(date_text)
    except (TypeError, ValueError):
        try:
            dt = datetime.fromisoformat(date_text.replace("Z", "+00:00"))
        except ValueError:
            return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc).isoformat()


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _child(item: ET.Element, name: str) -> ET.Element | None:
    for c in item:
        if _local(c.tag).lower() == name.lower():
            return c
    return None


def _text(item: ET.Element, name: str) -> str | None:
    c = _child(item, name)
    return c.text if c is not None else None


def _fetch(url: str) -> bytes:
    resp = httpx.get(url, headers=HEADERS, timeout=TIMEOUT, follow_redirects=True)
    resp.raise_for_status()
    return resp.content


def _parse_rss(raw: bytes, source_name: str) -> list[dict[str, Any]]:
    root = ET.fromstring(raw)
    articles = []
    for item in root.iter("item"):
        title = _clean(_text(item, "title"))
        if not title:
            continue
        link = (_text(item, "link") or "").strip()
        summary = _clean(_text(item, "description"))
        src_el = _child(item, "source")
        source = _clean(src_el.text) if src_el is not None and src_el.text else source_name

        # Google News: "Headline - Publisher"; description just repeats the title.
        if "news.google.com" in link:
            if source and title.endswith(f" - {source}"):
                title = title[: -len(source) - 3]
            if summary.startswith(title) or len(summary) < 40:
                summary = ""
            summary = summary.replace(source, "").strip() if summary else ""
        # Bing: link is a redirect, the real URL is in ?url=
        if "bing.com/news/apiclick" in link:
            real = parse_qs(urlparse(link).query).get("url")
            if real:
                link = real[0]

        img = None
        for c in item:
            if _local(c.tag).lower() in ("thumbnail", "image", "content"):
                img = c.get("url") or (c.text.strip() if c.text and c.text.strip().startswith("http") else None)
                if img:
                    break

        articles.append(
            {
                "title": title,
                "summary": summary[:400] + ("…" if len(summary) > 400 else ""),
                "url": link,
                "source": source,
                "published": _iso(_text(item, "pubDate")),
                "image": img,
            }
        )
    return articles


def _sort_recent(articles: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return sorted(articles, key=lambda a: a.get("published") or "", reverse=True)


# ---------------------------------------------------------------- providers
def _thenews(query: str | None, limit: int) -> list[dict[str, Any]]:
    token = os.environ.get("THENEWS_API_TOKEN")
    if not token:
        raise NewsError("THENEWS_API_TOKEN not set")
    params: dict[str, Any] = {"api_token": token, "language": "en", "limit": min(limit, 3)}
    url = THENEWS_TOP
    if query:
        url, params["search"] = THENEWS_ALL, query
    resp = httpx.get(url, params=params, timeout=TIMEOUT)
    resp.raise_for_status()
    return [
        {
            "title": a.get("title", ""),
            "summary": a.get("description") or a.get("snippet") or "",
            "url": a.get("url"),
            "source": a.get("source"),
            "published": _iso(a.get("published_at")),
            "image": a.get("image_url"),
        }
        for a in resp.json().get("data", [])
    ]


def _bbc_top(_: str | None, limit: int) -> list[dict[str, Any]]:
    return _parse_rss(_fetch(BBC_TOP), "BBC News")


def _google_top(_: str | None, limit: int) -> list[dict[str, Any]]:
    return _parse_rss(_fetch(GOOGLE_TOP), "Google News")


def _bing_search(query: str | None, limit: int) -> list[dict[str, Any]]:
    return _sort_recent(_parse_rss(_fetch(BING_SEARCH.format(q=quote_plus(query or ""))), "Bing News"))


def _google_search(query: str | None, limit: int) -> list[dict[str, Any]]:
    return _sort_recent(_parse_rss(_fetch(GOOGLE_SEARCH.format(q=quote_plus(query or ""))), "Google News"))


Provider = tuple[str, Callable[[str | None, int], list[dict[str, Any]]]]


def _run_chain(chain: list[Provider], query: str | None, limit: int) -> dict[str, Any]:
    errors: list[str] = []
    for name, fn in chain:
        if name == "TheNews API" and not os.environ.get("THENEWS_API_TOKEN"):
            continue  # optional provider, silently skipped without a key
        try:
            articles = [a for a in fn(query, limit) if a.get("title")]
        except (httpx.HTTPError, ET.ParseError, NewsError, ValueError) as exc:
            errors.append(f"{name}: {exc.__class__.__name__}")
            continue
        if articles:
            return {
                "query": query,
                "provider": name,
                "fallback_used": bool(errors),
                "provider_errors": errors,
                "articles": articles[:limit],
                "total_available": len(articles),
            }
        errors.append(f"{name}: no results")
    if query and all("no results" in e for e in errors):
        return {"query": query, "provider": None, "fallback_used": False,
                "provider_errors": errors, "articles": [], "total_available": 0}
    raise NewsError("All news sources are unavailable right now (" + "; ".join(errors) + ").")


def top_headlines(limit: int = 10) -> dict[str, Any]:
    limit = max(1, min(int(limit), 30))
    chain: list[Provider] = [("TheNews API", _thenews), ("BBC News RSS", _bbc_top), ("Google News RSS", _google_top)]
    return _run_chain(chain, None, limit)


def search_news(query: str, limit: int = 10) -> dict[str, Any]:
    query = (query or "").strip()
    if not query:
        return top_headlines(limit)
    limit = max(1, min(int(limit), 30))
    chain: list[Provider] = [("TheNews API", _thenews), ("Bing News RSS", _bing_search), ("Google News RSS", _google_search)]
    return _run_chain(chain, query, limit)
