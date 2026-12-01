from pathlib import Path

import pytest

from docsqa.chunking import Document
from docsqa.index import Index, load_documents


def test_load_documents_reads_supported_files_in_order(tmp_path: Path) -> None:
    (tmp_path / "b.md").write_text("bee")
    (tmp_path / "a.txt").write_text("ay")
    (tmp_path / "skip.py").write_text("print()")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "c.markdown").write_text("see")

    docs = load_documents([tmp_path])

    assert [Path(d.source).name for d in docs] == ["a.txt", "b.md", "c.markdown"]


def test_load_documents_rejects_missing_and_unsupported(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_documents([tmp_path / "nope.md"])
    bad = tmp_path / "x.pdf"
    bad.write_bytes(b"%PDF")
    with pytest.raises(ValueError):
        load_documents([bad])


def test_search_finds_the_right_document(example_index: Index) -> None:
    hits = example_index.search("how long do I have to get a refund", k=2)
    assert hits[0].chunk.source.endswith("refunds.md")
    assert hits[0].score >= hits[-1].score


def test_save_and_load_round_trip(tmp_path: Path, example_index: Index) -> None:
    path = tmp_path / "nested" / "index.json"
    example_index.save(path)
    loaded = Index.load(path)

    assert loaded.chunks == example_index.chunks
    assert loaded.search("express shipping cost")[0].chunk.source.endswith("shipping.md")


def test_load_rejects_other_versions(tmp_path: Path) -> None:
    path = tmp_path / "index.json"
    path.write_text('{"version": 99, "chunks": []}')
    with pytest.raises(ValueError, match="version"):
        Index.load(path)


def test_add_replaces_documents_with_the_same_source() -> None:
    index = Index.from_documents([Document("a.md", "apples are red"), Document("b.md", "bananas")])
    updated = index.add([Document("a.md", "apples are green")])

    assert updated.sources == ["a.md", "b.md"]
    assert "green" in updated.search("apples")[0].chunk.text
    assert "red" in index.search("apples")[0].chunk.text
