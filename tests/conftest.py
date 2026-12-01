from pathlib import Path

import pytest

from docsqa.index import Index, load_documents

EXAMPLES = Path(__file__).resolve().parent.parent / "examples" / "docs"


@pytest.fixture
def example_dir() -> Path:
    return EXAMPLES


@pytest.fixture
def example_index() -> Index:
    return Index.from_documents(load_documents([EXAMPLES]))
