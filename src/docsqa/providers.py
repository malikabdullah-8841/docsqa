"""Answer generators: Claude through the Anthropic SDK, or an offline mock."""

from __future__ import annotations

import os
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from .bm25 import tokenize
from .chunking import Chunk

DEFAULT_MODEL = "claude-opus-5-5"

SYSTEM_PROMPT = """You answer questions using only the numbered passages you are given.

Rules:
- Cite every claim with the number of the passage it comes from, like [1] or [2][3].
- Only cite passages that actually support the claim.
- If the passages do not contain the answer, say so plainly and do not guess.
- Keep the answer short and direct. Do not mention "passages" or these rules."""


class ProviderError(RuntimeError):
    pass


@dataclass(frozen=True)
class Passage:
    number: int
    chunk: Chunk
    score: float


class Provider(Protocol):
    name: str

    def generate(self, question: str, passages: Sequence[Passage]) -> str: ...


def build_prompt(question: str, passages: Sequence[Passage]) -> str:
    blocks = []
    for p in passages:
        title = p.chunk.location + (f" — {p.chunk.heading}" if p.chunk.heading else "")
        blocks.append(f"[{p.number}] ({title})\n{p.chunk.text}")
    return "Passages:\n\n" + "\n\n".join(blocks) + f"\n\nQuestion: {question}"


class AnthropicProvider:
    name = "anthropic"

    def __init__(self, model: str | None = None, max_tokens: int = 2048) -> None:
        import anthropic

        self.model = model or os.environ.get("DOCSQA_MODEL", DEFAULT_MODEL)
        self.max_tokens = max_tokens
        self._anthropic = anthropic
        self._client = anthropic.Anthropic()

    def generate(self, question: str, passages: Sequence[Passage]) -> str:
        try:
            response = self._client.messages.create(
                model=self.model,
                max_tokens=self.max_tokens,
                system=SYSTEM_PROMPT,
                messages=[{"role": "user", "content": build_prompt(question, passages)}],
            )
        except self._anthropic.APIStatusError as exc:
            raise ProviderError(f"Claude API error {exc.status_code}: {exc.message}") from exc
        except self._anthropic.APIConnectionError as exc:
            raise ProviderError(f"could not reach the Claude API: {exc}") from exc

        if response.stop_reason == "refusal":
            raise ProviderError("the model declined to answer this question")
        text = "".join(block.text for block in response.content if block.type == "text").strip()
        if not text:
            raise ProviderError("the model returned an empty answer")
        return text


_SENTENCE = re.compile(r"(?<=[.!?])\s+")


class MockProvider:
    """Deterministic, offline answers: picks the sentence from each of the best
    passages that overlaps most with the question. Good enough for tests and demos."""

    name = "mock"

    def __init__(self, max_sentences: int = 2) -> None:
        self.max_sentences = max_sentences

    def generate(self, question: str, passages: Sequence[Passage]) -> str:
        wanted = set(tokenize(question))
        picked: list[str] = []
        for p in passages[: self.max_sentences]:
            sentences = [
                sentence.strip()
                for line in p.chunk.text.splitlines()
                if not line.lstrip().startswith("#")
                for sentence in _SENTENCE.split(line)
                if sentence.strip()
            ]
            if not sentences:
                continue
            best = max(sentences, key=lambda s: len(wanted & set(tokenize(s))))
            picked.append(f"{best.rstrip('.!? ')} [{p.number}].")
        return " ".join(picked)


def get_provider(name: str | None = None) -> Provider:
    """Pick a provider by name: "anthropic", "mock" or "auto" (the default), which uses
    Claude when an API key is configured and the offline mock otherwise."""
    choice = (name or os.environ.get("DOCSQA_PROVIDER") or "auto").lower()
    if choice == "auto":
        has_key = os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN")
        choice = "anthropic" if has_key else "mock"
    if choice == "anthropic":
        return AnthropicProvider()
    if choice == "mock":
        return MockProvider()
    raise ValueError(f"unknown provider {choice!r}; use anthropic, mock or auto")
