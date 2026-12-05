"""Load documents from disk, chunk them and keep a searchable index."""

from __future__ import annotations

import json
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

from .bm25 import BM25, tokenize
from .chunking import Chunk, Document, chunk_document
from .pdf import pdf_document, read_pdf_pages

SUPPORTED_SUFFIXES = (".md", ".markdown", ".txt", ".pdf")
INDEX_VERSION = 1


def load_documents(paths: Iterable[str | Path]) -> list[Document]:
    """Read every supported file under the given files or directories, in a stable order."""
    files: list[Path] = []
    for raw in paths:
        path = Path(raw)
        if path.is_dir():
            files.extend(
                p
                for p in sorted(path.rglob("*"))
                if p.is_file() and p.suffix.lower() in SUPPORTED_SUFFIXES
            )
        elif path.is_file():
            if path.suffix.lower() not in SUPPORTED_SUFFIXES:
                raise ValueError(f"unsupported file type: {path}")
            files.append(path)
        else:
            raise FileNotFoundError(path)

    seen: set[str] = set()
    docs: list[Document] = []
    for file in files:
        source = file.as_posix()
        if source in seen:
            continue
        seen.add(source)
        docs.append(read_document(file, source))
    return docs


def read_document(file: Path, source: str | None = None) -> Document:
    """Read one supported file. PDFs keep their page boundaries for citations."""
    source = source or file.as_posix()
    if file.suffix.lower() == ".pdf":
        return pdf_document(source, read_pdf_pages(file))
    return Document(source=source, text=file.read_text(encoding="utf-8", errors="replace"))


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float


class Index:
    def __init__(self, chunks: Sequence[Chunk] = ()):
        self.chunks: list[Chunk] = list(chunks)
        self._bm25 = BM25([self._terms(c) for c in self.chunks])

    @staticmethod
    def _terms(chunk: Chunk) -> list[str]:
        # The section heading and file name carry a lot of signal for short chunks.
        extra = f"{chunk.heading or ''} {Path(chunk.source).stem}"
        return tokenize(f"{chunk.text} {extra}")

    @classmethod
    def from_documents(cls, docs: Iterable[Document], max_words: int = 120) -> Index:
        return cls([c for doc in docs for c in chunk_document(doc, max_words)])

    @property
    def sources(self) -> list[str]:
        return sorted({c.source for c in self.chunks})

    def add(self, docs: Iterable[Document], max_words: int = 120) -> Index:
        """Return a new index with these documents added, replacing any with the same source."""
        new_docs = list(docs)
        replaced = {d.source for d in new_docs}
        kept = [c for c in self.chunks if c.source not in replaced]
        fresh = [c for doc in new_docs for c in chunk_document(doc, max_words)]
        return Index(kept + fresh)

    def search(self, query: str, k: int = 4) -> list[Hit]:
        if k < 1 or not self.chunks:
            return []
        return [Hit(self.chunks[i], score) for i, score in self._bm25.top(tokenize(query), k)]

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"version": INDEX_VERSION, "chunks": [asdict(c) for c in self.chunks]}
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        tmp.replace(path)

    @classmethod
    def load(cls, path: str | Path) -> Index:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if payload.get("version") != INDEX_VERSION:
            raise ValueError(f"unsupported index version in {path}; run `docsqa ingest` again")
        return cls([Chunk(**c) for c in payload["chunks"]])
