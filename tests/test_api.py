from pathlib import Path

from fastapi.testclient import TestClient

from docsqa.api import create_app
from docsqa.index import Index
from docsqa.providers import MockProvider


def client_for(index: Index, index_path: Path | None = None) -> TestClient:
    return TestClient(create_app(index=index, provider=MockProvider(), index_path=index_path))


def test_health_and_sources(example_index: Index) -> None:
    client = client_for(example_index)
    health = client.get("/health").json()

    assert health["status"] == "ok"
    assert health["documents"] == 3
    assert len(client.get("/sources").json()) == 3


def test_ask_returns_answer_with_citations(example_index: Index) -> None:
    res = client_for(example_index).post("/ask", json={"question": "How do I reset my password?"})

    assert res.status_code == 200
    body = res.json()
    assert "[1]" in body["answer"]
    first = body["citations"][0]
    assert first["number"] == 1
    assert first["source"].endswith("accounts.txt")
    assert first["location"].startswith(first["source"] + ":")


def test_ask_validates_input(example_index: Index) -> None:
    client = client_for(example_index)
    assert client.post("/ask", json={"question": ""}).status_code == 422
    assert client.post("/ask", json={"question": "   "}).status_code == 422
    assert client.post("/ask", json={"question": "x", "k": 0}).status_code == 422


def test_documents_endpoint_adds_and_persists(tmp_path: Path) -> None:
    path = tmp_path / "index.json"
    client = client_for(Index(), index_path=path)

    res = client.post(
        "/documents",
        json={"documents": [{"source": "pets.md", "text": "# Pets\n\nCats sleep 15 hours a day."}]},
    )
    assert res.json() == {"documents": 1, "chunks": 1}
    assert Index.load(path).sources == ["pets.md"]

    answer = client.post("/ask", json={"question": "How long do cats sleep?"}).json()
    assert "15 hours" in answer["answer"]
    assert answer["citations"][0]["heading"] == "Pets"
