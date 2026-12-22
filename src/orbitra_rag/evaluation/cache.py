"""On-disk caches for embeddings and LLM calls.

The free Gemini tier has tight per-minute / per-day quotas. Caching makes evaluation runs
reproducible and cheap: re-running an unchanged configuration costs no API calls, and only the
parts that a change actually affects (e.g. new prompts after query rewriting) are recomputed.
Keys include the model name and the full input, so a changed prompt or model never hits a stale entry.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from ..config import PROJECT_ROOT
from ..llm import ChatResponse, LLMUnavailableError, Message

CACHE_DIR = PROJECT_ROOT / ".cache" / "eval"


def make_key(*parts: Any) -> str:
    return hashlib.sha256(json.dumps(parts, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()


class JsonlCache:
    """Append-only key -> JSON value store (one JSON object per line)."""

    def __init__(self, path: Path, enabled: bool = True) -> None:
        self.path = path
        self.enabled = enabled
        self._data: dict[str, Any] = {}
        if enabled and path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    item = json.loads(line)
                    self._data[item["k"]] = item["v"]

    def get(self, key: str) -> Any | None:
        return self._data.get(key) if self.enabled else None

    def set(self, key: str, value: Any) -> None:
        if not self.enabled:
            return
        self._data[key] = value
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"k": key, "v": value}, ensure_ascii=False) + "\n")


class CachedEmbeddings:
    """Drop-in replacement for EmbeddingsClient (embed_query / embed_documents) with a disk cache."""

    def __init__(self, inner, enabled: bool = True) -> None:
        self.inner = inner
        self.model, self.dim = inner.model, inner.dim
        self.cache = JsonlCache(CACHE_DIR / "embeddings.jsonl", enabled)
        self.api_calls = 0

    def _key(self, text: str) -> str:
        return make_key("emb", self.model, self.dim, " ".join(text.split()))

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        if not self.cache.enabled:
            self.api_calls += 1
            return self.inner.embed_documents(list(texts))
        missing = list(dict.fromkeys(t for t in texts if self.cache.get(self._key(t)) is None))
        if missing:
            self.api_calls += 1
            for text, vec in zip(missing, self.inner.embed_documents(missing)):
                self.cache.set(self._key(text), vec)
        return [self.cache.get(self._key(t)) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]


class CachedLLM:
    """Wraps LLMClient.chat with a disk cache and a simple requests-per-minute throttle."""

    def __init__(
        self, inner, namespace: str, enabled: bool = True, rpm: float = 0, outage_retries: int = 3, outage_wait_s: float = 30
    ) -> None:
        self.inner = inner
        # A batch evaluation can wait out a provider outage (all models timed out / overloaded),
        # so that infrastructure hiccups do not show up as wrong answers.
        self.outage_retries = outage_retries
        self.outage_wait_s = outage_wait_s
        self.namespace = namespace
        self.cache = JsonlCache(CACHE_DIR / f"llm_{namespace}.jsonl", enabled)
        self.min_interval = 60.0 / rpm if rpm else 0.0
        self._last_call = 0.0
        self.api_calls = 0
        self.cache_hits = 0

    @property
    def models(self) -> list[str]:
        return self.inner.models

    def chat(self, messages: list[Message]) -> ChatResponse:
        key = make_key(self.namespace, self.inner.models, self.inner.temperature, messages)
        cached = self.cache.get(key)
        if cached is not None:
            self.cache_hits += 1
            return ChatResponse(**cached)

        wait = self.min_interval - (time.monotonic() - self._last_call)
        if wait > 0:
            time.sleep(wait)
        self._last_call = time.monotonic()
        for attempt in range(self.outage_retries + 1):
            self.api_calls += 1
            try:
                response = self.inner.chat(messages)
                break
            except LLMUnavailableError:
                if attempt == self.outage_retries:
                    raise
                time.sleep(self.outage_wait_s)
        self._last_call = time.monotonic()
        self.cache.set(
            key,
            {
                "text": response.text,
                "model": response.model,
                "latency_s": response.latency_s,
                "usage": response.usage,
                "finish_reason": response.finish_reason,
            },
        )
        return response

    def ask(self, prompt: str, system: str | None = None) -> ChatResponse:
        return self.chat(self.inner.build_messages(prompt, system))


class CachedReranker:
    """Cross-encoder scores cached by (model, query, chunk text); the model is loaded only on a cache miss."""

    def __init__(self, model_name: str | None = None, enabled: bool = True) -> None:
        from ..rerank import DEFAULT_RERANK_MODEL

        self.model_name = model_name or DEFAULT_RERANK_MODEL
        self.cache = JsonlCache(CACHE_DIR / "rerank.jsonl", enabled)
        self._inner = None
        self.computed = 0

    def score(self, query: str, texts: list[str]) -> list[float]:
        keys = [make_key("rerank", self.model_name, query, t) for t in texts]
        missing = [i for i, k in enumerate(keys) if self.cache.get(k) is None]
        if missing:
            if self._inner is None:
                from ..rerank import CrossEncoderReranker

                self._inner = CrossEncoderReranker(self.model_name)
            scores = self._inner.score(query, [texts[i] for i in missing])
            for i, sc in zip(missing, scores):
                self.cache.set(keys[i], sc)
            self.computed += len(missing)
        return [self.cache.get(k) for k in keys]
