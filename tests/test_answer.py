from collections.abc import Sequence

import pytest

from docsqa.answer import NO_RESULTS, ask, resolve_citations
from docsqa.chunking import Chunk
from docsqa.index import Index
from docsqa.providers import MockProvider, Passage


def passage(n: int, source: str = "a.md") -> Passage:
    return Passage(n, Chunk(f"{source}#{n}", source, f"text {n}", n, n), 1.0)


class FixedProvider:
    name = "fixed"

    def __init__(self, reply: str) -> None:
        self.reply = reply
        self.calls: list[tuple[str, int]] = []

    def generate(self, question: str, passages: Sequence[Passage]) -> str:
        self.calls.append((question, len(passages)))
        return self.reply


def test_citations_are_renumbered_in_order_of_use() -> None:
    passages = [passage(1), passage(2), passage(3)]
    text, cited = resolve_citations("B is true [3]. A too [1][3].", passages)

    assert text == "B is true [1]. A too [2][1]."
    assert [(p.number, p.chunk.id) for p in cited] == [(1, "a.md#3"), (2, "a.md#1")]


def test_unknown_citations_are_dropped() -> None:
    text, cited = resolve_citations("Made up [7]. Real [1].", [passage(1)])
    assert text == "Made up. Real [1]."
    assert [p.number for p in cited] == [1]


def test_ask_passes_retrieved_passages_to_provider(example_index: Index) -> None:
    provider = FixedProvider("Within 30 days [1].")
    answer = ask(example_index, "  refund window?  ", provider, k=3)

    assert provider.calls == [("refund window?", len(answer.retrieved))]
    assert answer.text == "Within 30 days [1]."
    assert answer.citations[0].chunk == answer.retrieved[0].chunk


def test_ask_without_matches_skips_the_provider(example_index: Index) -> None:
    provider = FixedProvider("should not be used")
    answer = ask(example_index, "quantum chromodynamics", provider)

    assert answer.text == NO_RESULTS
    assert answer.citations == []
    assert provider.calls == []


def test_ask_rejects_blank_questions(example_index: Index) -> None:
    with pytest.raises(ValueError):
        ask(example_index, "   ", MockProvider())


def test_mock_provider_answers_with_citations(example_index: Index) -> None:
    answer = ask(example_index, "How much does express shipping cost?", MockProvider())

    assert "$15" in answer.text
    assert answer.citations[0].chunk.source.endswith("shipping.md")
    assert "[1]" in answer.text


def test_mock_provider_does_not_merge_title_lines_into_sentences() -> None:
    chunk = Chunk("a.txt#0", "a.txt", "Account security\nTurn on two-factor in Settings.", 1, 2)
    reply = MockProvider().generate("turn on two-factor", [Passage(1, chunk, 1.0)])
    assert reply == "Turn on two-factor in Settings [1]."
