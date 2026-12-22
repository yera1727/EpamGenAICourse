"""LLM client: chat completions through the OpenAI-compatible API (Gemini / DIAL / OpenAI).

Resilience: free LLM tiers often answer 503 ("model overloaded") or 429 (rate limit). Every call
(including streaming) is retried a couple of times, and if the primary model is still unavailable
the client falls back to the next model from CHAT_FALLBACK_MODELS.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from typing import TypeVar

import openai
from tenacity import (
    Retrying,
    retry_if_exception_type,
    retry_if_not_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from .config import Settings, get_settings
from .providers import create_openai_client

logger = logging.getLogger(__name__)

# Temporary problems: retry the same model, then fall back to the next one.
_RETRYABLE = (
    openai.RateLimitError,
    openai.APIConnectionError,
    openai.InternalServerError,  # 500 / 503 "model overloaded"
)
# Skip straight to the next model: the model is not available for this key (404), or it timed out
# (an overloaded model often hangs until the timeout, so waiting for it again is too slow for the UI).
_SKIP_MODEL = (openai.NotFoundError, openai.APITimeoutError)

T = TypeVar("T")
Message = dict[str, str]  # {"role": "system" | "user" | "assistant", "content": "..."}


class LLMUnavailableError(RuntimeError):
    """All configured chat models failed with temporary errors."""


@dataclass
class ChatResponse:
    text: str
    model: str
    latency_s: float
    usage: dict[str, int] = field(default_factory=dict)
    finish_reason: str | None = None


class LLMClient:
    """Simple request/response (and streaming) access to a chat model, with retries and fallback."""

    def __init__(
        self,
        settings: Settings | None = None,
        client: openai.OpenAI | None = None,
        temperature: float = 0.1,
        max_tokens: int | None = None,
        attempts_per_model: int = 2,
        models: list[str] | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        # `models` overrides the configured primary + fallback chain (used e.g. by the eval judge)
        chain = models or [self.settings.chat_model, *self.settings.chat_fallback_models]
        self.model = chain[0]
        self.models = list(dict.fromkeys(chain))
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.attempts_per_model = attempts_per_model
        self.wait = wait_exponential(multiplier=1, min=1, max=4)  # short waits: a user is waiting in the UI
        self.last_model: str | None = None  # model that produced the most recent answer
        self._client = client or create_openai_client(self.settings)

    # ------------------------------------------------------------------ public API

    def ask(self, prompt: str, system: str | None = None) -> ChatResponse:
        """One question -> one answer."""
        return self.chat(self.build_messages(prompt, system))

    def chat(self, messages: list[Message]) -> ChatResponse:
        started = time.perf_counter()
        response, model = self._with_fallback(
            lambda m: self._client.chat.completions.create(**self._request_kwargs(messages, m))
        )
        latency = time.perf_counter() - started

        choice = response.choices[0]
        usage = {}
        if response.usage:
            usage = {
                "prompt_tokens": response.usage.prompt_tokens,
                "completion_tokens": response.usage.completion_tokens,
                "total_tokens": response.usage.total_tokens,
            }
        logger.debug("LLM %s answered in %.2fs, usage=%s", model, latency, usage)
        return ChatResponse(
            text=(choice.message.content or "").strip(),
            model=response.model or model,
            latency_s=latency,
            usage=usage,
            finish_reason=choice.finish_reason,
        )

    def stream(self, messages: list[Message]) -> Iterator[str]:
        """Yield the answer piece by piece (for UIs that show text as it is generated).

        Opening the stream is retried / falls back like `chat()`; 503 errors happen at that point.
        """
        response, _ = self._with_fallback(
            lambda m: self._client.chat.completions.create(**self._request_kwargs(messages, m), stream=True)
        )
        for event in response:
            if event.choices and event.choices[0].delta.content:
                yield event.choices[0].delta.content

    # ------------------------------------------------------------------ helpers

    @staticmethod
    def build_messages(prompt: str, system: str | None = None) -> list[Message]:
        if not prompt.strip():
            raise ValueError("Prompt must not be empty")
        messages: list[Message] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        return messages

    def _request_kwargs(self, messages: list[Message], model: str) -> dict:
        kwargs: dict = {"model": model, "messages": messages, "temperature": self.temperature}
        if self.max_tokens:
            kwargs["max_tokens"] = self.max_tokens
        return kwargs

    def _with_fallback(self, call: Callable[[str], T]) -> tuple[T, str]:
        """Run `call(model)` with retries, moving to the next model on persistent failure."""
        errors: list[str] = []
        for model in self.models:
            retrying = Retrying(
                # APITimeoutError subclasses APIConnectionError, so exclude it explicitly
                retry=retry_if_exception_type(_RETRYABLE) & retry_if_not_exception_type(_SKIP_MODEL),
                stop=stop_after_attempt(self.attempts_per_model),
                wait=self.wait,
                reraise=True,
            )
            try:
                result = retrying(call, model)
                if model != self.model:
                    logger.warning("Primary model %s unavailable, answered by fallback %s", self.model, model)
                self.last_model = model
                return result, model
            except _RETRYABLE + _SKIP_MODEL as exc:
                status = getattr(exc, "status_code", None) or type(exc).__name__
                logger.warning("Model %s failed (%s), trying next model", model, status)
                errors.append(f"{model}: {status}")
        raise LLMUnavailableError(
            "The language model is temporarily unavailable (" + ", ".join(errors) + "). Please try again in a minute."
        )
