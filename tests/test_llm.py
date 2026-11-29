"""Offline unit tests for LLMClient (the chat API is replaced by a fake)."""

from __future__ import annotations

import dataclasses
import unittest
from types import SimpleNamespace

import httpx
import openai
from tenacity import wait_none

from orbitra_rag.config import get_settings
from orbitra_rag.llm import LLMClient, LLMUnavailableError


class FakeCompletions:
    def __init__(self):
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        if kwargs.get("stream"):
            return iter(
                [SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=p))]) for p in ("Hel", "lo", None)]
            )
        message = SimpleNamespace(content="  Hello!  ")
        return SimpleNamespace(
            model="fake-model",
            choices=[SimpleNamespace(message=message, finish_reason="stop")],
            usage=SimpleNamespace(prompt_tokens=5, completion_tokens=2, total_tokens=7),
        )


def api_error(cls, status):
    request = httpx.Request("POST", "http://fake")
    return cls("error", response=httpx.Response(status, request=request), body=None)


class FlakyCompletions(FakeCompletions):
    """Fails with the given errors per model, then answers normally."""

    def __init__(self, failures: dict[str, list[Exception]]):
        super().__init__()
        self.failures = failures

    def create(self, **kwargs):
        pending = self.failures.get(kwargs["model"], [])
        if pending:
            self.calls.append(kwargs)
            raise pending.pop(0)
        return super().create(**kwargs)


def make_llm(completions=None, **kwargs):
    completions = completions or FakeCompletions()
    client = SimpleNamespace(chat=SimpleNamespace(completions=completions))
    settings = dataclasses.replace(get_settings(), chat_model="main", chat_fallback_models=("backup-1", "backup-2"))
    llm = LLMClient(settings=settings, client=client, **kwargs)
    llm.wait = wait_none()
    return llm, completions


class LLMClientTest(unittest.TestCase):
    def test_ask_returns_text_and_usage(self):
        llm, api = make_llm()
        response = llm.ask("Hi", system="Be brief")
        self.assertEqual(response.text, "Hello!")
        self.assertEqual(response.usage["total_tokens"], 7)
        self.assertEqual(response.finish_reason, "stop")
        self.assertEqual(
            api.calls[0]["messages"],
            [{"role": "system", "content": "Be brief"}, {"role": "user", "content": "Hi"}],
        )

    def test_request_parameters(self):
        llm, api = make_llm(temperature=0.3, max_tokens=100)
        llm.ask("Hi")
        self.assertEqual(api.calls[0]["temperature"], 0.3)
        self.assertEqual(api.calls[0]["max_tokens"], 100)

    def test_max_tokens_omitted_by_default(self):
        llm, api = make_llm()
        llm.ask("Hi")
        self.assertNotIn("max_tokens", api.calls[0])

    def test_stream_skips_empty_deltas(self):
        llm, _ = make_llm()
        self.assertEqual("".join(llm.stream([{"role": "user", "content": "Hi"}])), "Hello")

    def test_retries_same_model_on_503(self):
        api = FlakyCompletions({"main": [api_error(openai.InternalServerError, 503)]})
        llm, _ = make_llm(api)
        self.assertEqual(llm.ask("Hi").text, "Hello!")
        self.assertEqual([c["model"] for c in api.calls], ["main", "main"])
        self.assertEqual(llm.last_model, "main")

    def test_falls_back_when_primary_is_overloaded(self):
        api = FlakyCompletions({"main": [api_error(openai.InternalServerError, 503)] * 2})
        llm, _ = make_llm(api)
        self.assertEqual(llm.ask("Hi").text, "Hello!")
        self.assertEqual([c["model"] for c in api.calls], ["main", "main", "backup-1"])
        self.assertEqual(llm.last_model, "backup-1")

    def test_skips_unknown_model_without_retry(self):
        api = FlakyCompletions({"main": [api_error(openai.NotFoundError, 404)]})
        llm, _ = make_llm(api)
        llm.ask("Hi")
        self.assertEqual([c["model"] for c in api.calls], ["main", "backup-1"])

    def test_timeout_skips_to_next_model_without_retry(self):
        api = FlakyCompletions({"main": [openai.APITimeoutError(request=httpx.Request("POST", "http://fake"))]})
        llm, _ = make_llm(api)
        llm.ask("Hi")
        self.assertEqual([c["model"] for c in api.calls], ["main", "backup-1"])

    def test_stream_also_falls_back(self):
        api = FlakyCompletions({"main": [api_error(openai.InternalServerError, 503)] * 2})
        llm, _ = make_llm(api)
        self.assertEqual("".join(llm.stream([{"role": "user", "content": "Hi"}])), "Hello")
        self.assertEqual(llm.last_model, "backup-1")

    def test_all_models_down_raises_friendly_error(self):
        overloaded = lambda: [api_error(openai.InternalServerError, 503)] * 2  # noqa: E731
        api = FlakyCompletions({"main": overloaded(), "backup-1": overloaded(), "backup-2": overloaded()})
        llm, _ = make_llm(api)
        with self.assertRaises(LLMUnavailableError) as ctx:
            llm.ask("Hi")
        self.assertIn("temporarily unavailable", str(ctx.exception))

    def test_bad_request_is_not_retried(self):
        api = FlakyCompletions({"main": [api_error(openai.BadRequestError, 400)]})
        llm, _ = make_llm(api)
        with self.assertRaises(openai.BadRequestError):
            llm.ask("Hi")
        self.assertEqual(len(api.calls), 1)

    def test_empty_prompt_rejected(self):
        llm, _ = make_llm()
        with self.assertRaises(ValueError):
            llm.ask("   ")


if __name__ == "__main__":
    unittest.main()
