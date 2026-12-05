"""Extract text from PDF files, one string per page."""

from __future__ import annotations

from pathlib import Path

from pypdf import PdfReader
from pypdf.errors import PdfReadError

from .chunking import Document


class PdfError(ValueError):
    """A PDF could not be read (damaged, encrypted, or not a PDF at all)."""


def _clean(text: str) -> str:
    lines = [line.rstrip() for line in text.replace("\r\n", "\n").replace("\r", "\n").split("\n")]
    while lines and not lines[-1]:
        lines.pop()
    while lines and not lines[0]:
        lines.pop(0)
    return "\n".join(lines)


def read_pdf_pages(path: str | Path) -> list[str]:
    """Return the text of every page. Pages without a text layer (scans) come back empty."""
    try:
        reader = PdfReader(path)
        if reader.is_encrypted and not reader.decrypt(""):
            raise PdfError(f"{path}: PDF is password protected")
        return [_clean(page.extract_text() or "") for page in reader.pages]
    except PdfError:
        raise
    except (PdfReadError, OSError, ValueError, KeyError) as exc:
        raise PdfError(f"{path}: could not read PDF ({exc})") from exc


def pdf_document(source: str, pages: list[str]) -> Document:
    """Join page texts into one document and remember the line each page starts on,
    so chunks can be cited by page number."""
    lines: list[str] = []
    starts: list[int] = []
    for text in pages:
        if lines:
            lines.append("")  # keep paragraphs from running across a page break
        starts.append(len(lines) + 1)
        lines.extend(text.split("\n") if text else [])
    return Document(source=source, text="\n".join(lines), page_starts=tuple(starts))
