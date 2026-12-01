"""Retrieve passages, ask the provider, and resolve the citations it used."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from .index import Index
from .providers import Passage, Provider

NO_RESULTS = "I couldn't find anything in the documents about that."

_CITATION = re.compile(r"\[(\d+)\]")


@dataclass(frozen=True)
class Answer:
    question: str
    text: str
    citations: list[Passage] = field(default_factory=list)
    retrieved: list[Passage] = field(default_factory=list)


def resolve_citations(text: str, passages: list[Passage]) -> tuple[str, list[Passage]]:
    """Return the text with citations to unknown passages removed, and the cited
    passages in order of first use, renumbered 1..n to match the text."""
    by_number = {p.number: p for p in passages}
    order: list[int] = []
    for match in _CITATION.finditer(text):
        n = int(match.group(1))
        if n in by_number and n not in order:
            order.append(n)
    renumber = {old: new for new, old in enumerate(order, start=1)}

    def replace(match: re.Match[str]) -> str:
        n = int(match.group(1))
        return f"[{renumber[n]}]" if n in renumber else ""

    cleaned = re.sub(r"[ \t]+([.,;:])", r"\1", _CITATION.sub(replace, text)).strip()
    cited = [Passage(renumber[n], by_number[n].chunk, by_number[n].score) for n in order]
    return cleaned, cited


def ask(index: Index, question: str, provider: Provider, k: int = 4) -> Answer:
    question = question.strip()
    if not question:
        raise ValueError("question must not be empty")
    hits = index.search(question, k)
    passages = [Passage(i, h.chunk, h.score) for i, h in enumerate(hits, start=1)]
    if not passages:
        return Answer(question, NO_RESULTS)
    raw = provider.generate(question, passages)
    text, cited = resolve_citations(raw, passages)
    return Answer(question, text, cited, passages)
