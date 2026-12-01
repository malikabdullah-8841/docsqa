from types import SimpleNamespace
from typing import Any

import anthropic
import httpx2
import pytest

from docsqa.chunking import Chunk
from docsqa.providers import (
    DEFAULT_MODEL,
    AnthropicProvider,
    MockProvider,
    Passage,
    ProviderError,
    build_prompt,
    get_provider,
)

PASSAGES = [Passage(1, Chunk("a.md#0", "a.md", "Refunds take 5 days.", 3, 4, "Refunds"), 2.0)]


class FakeMessages:
    def __init__(self, response: Any = None, error: Exception | None = None) -> None:
        self.response = response
        self.error = error
        self.kwargs: dict[str, Any] = {}

    def create(self, **kwargs: Any) -> Any:
        self.kwargs = kwargs
        if self.error:
            raise self.error
        return self.response


def make_provider(monkeypatch: pytest.MonkeyPatch, messages: FakeMessages) -> AnthropicProvider:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    provider = AnthropicProvider()
    provider._client = SimpleNamespace(messages=messages)  # type: ignore[assignment]
    return provider


def reply(text: str, stop_reason: str = "end_turn") -> SimpleNamespace:
    return SimpleNamespace(
        stop_reason=stop_reason, content=[SimpleNamespace(type="text", text=text)]
    )


def test_build_prompt_numbers_passages_with_locations() -> None:
    prompt = build_prompt("How long?", PASSAGES)
    assert "[1] (a.md:3-4 — Refunds)\nRefunds take 5 days." in prompt
    assert prompt.endswith("Question: How long?")


def test_anthropic_provider_sends_prompt_and_returns_text(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("DOCSQA_MODEL", raising=False)
    messages = FakeMessages(reply("Five days [1]."))
    provider = make_provider(monkeypatch, messages)

    assert provider.generate("How long?", PASSAGES) == "Five days [1]."
    assert messages.kwargs["model"] == DEFAULT_MODEL
    assert "cite" in messages.kwargs["system"].lower()
    assert messages.kwargs["messages"][0]["content"] == build_prompt("How long?", PASSAGES)


def test_model_comes_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DOCSQA_MODEL", "claude-sonnet-5-5")
    assert make_provider(monkeypatch, FakeMessages()).model == "claude-sonnet-5-5"


def test_refusal_becomes_provider_error(monkeypatch: pytest.MonkeyPatch) -> None:
    provider = make_provider(monkeypatch, FakeMessages(reply("", stop_reason="refusal")))
    with pytest.raises(ProviderError, match="declined"):
        provider.generate("q", PASSAGES)


def test_api_errors_become_provider_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    request = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")
    error = anthropic.APIConnectionError(request=request)
    provider = make_provider(monkeypatch, FakeMessages(error=error))
    with pytest.raises(ProviderError, match="could not reach"):
        provider.generate("q", PASSAGES)


def test_get_provider_auto_uses_mock_without_a_key(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "DOCSQA_PROVIDER"):
        monkeypatch.delenv(var, raising=False)
    assert isinstance(get_provider(), MockProvider)
    assert isinstance(get_provider("mock"), MockProvider)
    with pytest.raises(ValueError):
        get_provider("gpt")
