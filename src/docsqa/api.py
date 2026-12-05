"""HTTP API: ask questions and add documents over JSON."""

from __future__ import annotations

import os
import threading
from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from . import __version__
from .answer import Answer, ask
from .chunking import Document
from .index import Index
from .providers import Provider, ProviderError, get_provider

DEFAULT_INDEX_PATH = ".docsqa/index.json"


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    k: int = Field(default=4, ge=1, le=20)


class CitationOut(BaseModel):
    number: int
    source: str
    location: str
    heading: str | None
    page: int | None = None
    text: str
    score: float


class AskResponse(BaseModel):
    question: str
    answer: str
    citations: list[CitationOut]


class DocumentIn(BaseModel):
    source: str = Field(min_length=1, max_length=500)
    text: str = Field(max_length=2_000_000)


class IngestRequest(BaseModel):
    documents: list[DocumentIn] = Field(min_length=1, max_length=500)


class IngestResponse(BaseModel):
    documents: int
    chunks: int


def to_response(answer: Answer) -> AskResponse:
    return AskResponse(
        question=answer.question,
        answer=answer.text,
        citations=[
            CitationOut(
                number=p.number,
                source=p.chunk.source,
                location=p.chunk.location,
                heading=p.chunk.heading,
                page=p.chunk.page,
                text=p.chunk.text,
                score=round(p.score, 4),
            )
            for p in answer.citations
        ],
    )


class _State:
    def __init__(self, index: Index, provider: Provider | None) -> None:
        self.index = index
        self.provider = provider
        self.lock = threading.Lock()

    def get_provider(self) -> Provider:
        if self.provider is None:
            self.provider = get_provider()
        return self.provider


def create_app(
    index: Index | None = None,
    provider: Provider | None = None,
    index_path: str | Path | None = None,
) -> FastAPI:
    """Build the app. With index_path set, ingested documents are saved there."""
    path = Path(index_path) if index_path else None
    if index is None:
        index = Index.load(path) if path and path.exists() else Index()
    state = _State(index, provider)

    app = FastAPI(title="docsqa", version=__version__)

    @app.get("/health")
    def health() -> dict[str, object]:
        idx = state.index
        return {"status": "ok", "documents": len(idx.sources), "chunks": len(idx.chunks)}

    @app.get("/sources")
    def sources() -> list[str]:
        return state.index.sources

    @app.post("/ask", response_model=AskResponse)
    def ask_question(body: AskRequest) -> AskResponse:
        if not body.question.strip():
            raise HTTPException(status_code=422, detail="question must not be blank")
        try:
            answer = ask(state.index, body.question, state.get_provider(), k=body.k)
        except ProviderError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc
        return to_response(answer)

    @app.post("/documents", response_model=IngestResponse)
    def ingest(body: IngestRequest) -> IngestResponse:
        docs = [Document(d.source, d.text) for d in body.documents]
        with state.lock:
            updated = state.index.add(docs)
            if path:
                updated.save(path)
            state.index = updated
        return IngestResponse(documents=len(updated.sources), chunks=len(updated.chunks))

    return app


def app_from_env() -> FastAPI:
    return create_app(index_path=os.environ.get("DOCSQA_INDEX", DEFAULT_INDEX_PATH))
