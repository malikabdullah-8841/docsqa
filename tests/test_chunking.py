import pytest

from docsqa.chunking import Document, chunk_document


def test_headings_start_new_chunks_and_name_the_section() -> None:
    text = "# Intro\n\nHello there.\n\n## Setup\n\nInstall it.\nRun it.\n"
    chunks = chunk_document(Document("guide.md", text))

    assert [c.heading for c in chunks] == ["Intro", "Setup"]
    assert chunks[0].text == "# Intro\n\nHello there."
    assert (chunks[1].start_line, chunks[1].end_line) == (5, 8)
    assert chunks[1].location == "guide.md:5-8"


def test_paragraphs_are_packed_up_to_max_words() -> None:
    text = "one two three\n\nfour five six\n\nseven eight nine"
    chunks = chunk_document(Document("a.txt", text), max_words=6)

    assert [c.text for c in chunks] == ["one two three\n\nfour five six", "seven eight nine"]
    assert [c.id for c in chunks] == ["a.txt#0", "a.txt#1"]


def test_long_lines_are_split_into_word_windows() -> None:
    words = " ".join(f"w{i}" for i in range(25))
    chunks = chunk_document(Document("long.txt", words), max_words=10)

    assert [len(c.text.split()) for c in chunks] == [10, 10, 5]
    assert all(c.start_line == 1 for c in chunks)


def test_empty_document_has_no_chunks() -> None:
    assert chunk_document(Document("empty.md", "\n\n  \n")) == []


def test_max_words_must_be_positive() -> None:
    with pytest.raises(ValueError):
        chunk_document(Document("a.md", "x"), max_words=0)
