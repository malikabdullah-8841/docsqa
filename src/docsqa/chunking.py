"""Split documents into small, line-addressable chunks."""

from __future__ import annotations

import re
from bisect import bisect_right
from dataclasses import dataclass

_HEADING = re.compile(r"^\s{0,3}#{1,6}\s+(.*?)\s*#*\s*$")


@dataclass(frozen=True)
class Document:
    source: str
    text: str
    # Line numbers (1-based) where each page starts, for paged formats such as PDF.
    page_starts: tuple[int, ...] = ()

    def page_of(self, line: int) -> int | None:
        if not self.page_starts:
            return None
        return max(bisect_right(self.page_starts, line), 1)


@dataclass(frozen=True)
class Chunk:
    id: str
    source: str
    text: str
    start_line: int
    end_line: int
    heading: str | None = None
    page: int | None = None

    @property
    def location(self) -> str:
        if self.page is not None:
            return f"{self.source} p.{self.page}"
        if self.start_line == self.end_line:
            return f"{self.source}:{self.start_line}"
        return f"{self.source}:{self.start_line}-{self.end_line}"


@dataclass
class _Block:
    lines: list[str]
    start: int
    end: int
    heading: str | None
    page: int | None = None

    @property
    def words(self) -> int:
        return sum(len(line.split()) for line in self.lines)


def _blocks(doc: Document) -> list[_Block]:
    """Group lines into paragraphs. Headings start their own block and set the
    section name for the paragraphs under them. A paragraph never spans pages."""
    blocks: list[_Block] = []
    current: _Block | None = None
    heading: str | None = None

    for number, line in enumerate(doc.text.splitlines(), start=1):
        page = doc.page_of(number)
        if current is not None and current.page != page:
            current = None
        match = _HEADING.match(line)
        if match:
            heading = match.group(1) or heading
            current = None
            blocks.append(_Block([line.strip()], number, number, heading, page))
            continue
        if not line.strip():
            current = None
            continue
        if current is None:
            current = _Block([], number, number, heading, page)
            blocks.append(current)
        current.lines.append(line.strip())
        current.end = number
    return blocks


def _split_long(block: _Block, max_words: int) -> list[_Block]:
    """Break a paragraph that is longer than max_words on line boundaries,
    falling back to word windows for very long single lines."""
    if block.words <= max_words:
        return [block]
    parts: list[_Block] = []
    current: _Block | None = None
    for offset, line in enumerate(block.lines):
        number = block.start + offset
        words = line.split()
        if len(words) > max_words:
            current = None
            for i in range(0, len(words), max_words):
                window = " ".join(words[i : i + max_words])
                parts.append(_Block([window], number, number, block.heading, block.page))
            continue
        if current is None or current.words + len(words) > max_words:
            current = _Block([], number, number, block.heading, block.page)
            parts.append(current)
        current.lines.append(line)
        current.end = number
    return parts


def chunk_document(doc: Document, max_words: int = 120) -> list[Chunk]:
    """Pack consecutive paragraphs of the same section into chunks of at most
    max_words words. A heading or a new page always opens a new chunk."""
    if max_words < 1:
        raise ValueError("max_words must be positive")

    pieces = [part for block in _blocks(doc) for part in _split_long(block, max_words)]
    groups: list[list[_Block]] = []
    for piece in pieces:
        last = groups[-1] if groups else None
        is_heading = bool(_HEADING.match(piece.lines[0]))
        fits = last is not None and sum(b.words for b in last) + piece.words <= max_words
        same_section = last is not None and last[-1].heading == piece.heading
        same_page = last is not None and last[-1].page == piece.page
        if last is None or is_heading or not fits or not same_section or not same_page:
            groups.append([piece])
        else:
            last.append(piece)

    chunks: list[Chunk] = []
    for i, group in enumerate(groups):
        body = "\n\n".join("\n".join(b.lines) for b in group)
        chunks.append(
            Chunk(
                id=f"{doc.source}#{i}",
                source=doc.source,
                text=body,
                start_line=group[0].start,
                end_line=group[-1].end,
                heading=group[-1].heading,
                page=group[0].page,
            )
        )
    return chunks
