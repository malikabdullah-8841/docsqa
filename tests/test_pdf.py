from pathlib import Path

import pytest
from pdfutil import write_pdf

from docsqa.chunking import Document, chunk_document
from docsqa.index import Index, load_documents
from docsqa.pdf import PdfError, pdf_document, read_pdf_pages


def test_read_pdf_pages_returns_text_per_page(tmp_path: Path) -> None:
    pdf = write_pdf(tmp_path / "a.pdf", [["Hello world", "second line"], ["Page two"]])

    pages = read_pdf_pages(pdf)

    assert len(pages) == 2
    assert "Hello world" in pages[0] and "second line" in pages[0]
    assert pages[1] == "Page two"


def test_read_pdf_pages_rejects_broken_files(tmp_path: Path) -> None:
    bad = tmp_path / "bad.pdf"
    bad.write_bytes(b"this is not a pdf")
    with pytest.raises(PdfError, match=r"bad\.pdf"):
        read_pdf_pages(bad)


def test_pdf_document_records_where_each_page_starts() -> None:
    doc = pdf_document("r.pdf", ["one\ntwo", "", "three"])

    assert doc.page_starts == (1, 4, 5)
    assert [doc.page_of(n) for n in (1, 2, 4, 5)] == [1, 1, 2, 3]
    assert Document("x.md", "text").page_of(1) is None


def test_chunks_never_span_pages_and_cite_the_page() -> None:
    doc = pdf_document("r.pdf", ["alpha beta", "gamma delta"])

    chunks = chunk_document(doc, max_words=50)

    assert [(c.text, c.page) for c in chunks] == [("alpha beta", 1), ("gamma delta", 2)]
    assert chunks[1].location == "r.pdf p.2"


def test_a_long_page_is_split_but_keeps_its_page_number() -> None:
    words = " ".join(f"w{i}" for i in range(30))
    chunks = chunk_document(pdf_document("r.pdf", ["intro", words]), max_words=10)

    assert [c.page for c in chunks] == [1, 2, 2, 2]


def test_load_documents_picks_up_pdfs_and_search_cites_pages(tmp_path: Path) -> None:
    (tmp_path / "notes.md").write_text("# Notes\n\nNothing about holidays here.")
    write_pdf(
        tmp_path / "handbook.pdf",
        [
            ["Employee handbook", "Welcome to the company."],
            ["Holiday policy", "Staff get 25 days of paid holiday each year."],
        ],
    )

    index = Index.from_documents(load_documents([tmp_path]))
    top = index.search("how many days of paid holiday", k=1)[0].chunk

    assert [Path(s).name for s in index.sources] == ["handbook.pdf", "notes.md"]
    assert top.page == 2
    assert top.location.endswith("handbook.pdf p.2")


def test_page_numbers_survive_save_and_load(tmp_path: Path) -> None:
    index = Index.from_documents([pdf_document("r.pdf", ["first", "second"])])
    index.save(tmp_path / "index.json")

    loaded = Index.load(tmp_path / "index.json")

    assert [c.page for c in loaded.chunks] == [1, 2]
