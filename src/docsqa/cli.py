"""Command line interface: docsqa ingest | ask | serve."""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Sequence
from pathlib import Path

from .answer import ask
from .api import DEFAULT_INDEX_PATH, to_response
from .index import Index, load_documents
from .providers import ProviderError, get_provider


def _index_path(value: str | None) -> Path:
    return Path(value or os.environ.get("DOCSQA_INDEX", DEFAULT_INDEX_PATH))


def cmd_ingest(args: argparse.Namespace) -> int:
    try:
        docs = load_documents(args.paths)
    except (FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    if not docs:
        print("no .md, .txt or .pdf files found", file=sys.stderr)
        return 1
    index = Index.from_documents(docs, max_words=args.max_words)
    for doc in docs:
        if not doc.text.strip():
            print(f"warning: no text found in {doc.source} (scanned PDF?)", file=sys.stderr)
    path = _index_path(args.index)
    index.save(path)
    print(f"indexed {len(docs)} documents into {len(index.chunks)} chunks -> {path}")
    return 0


def cmd_ask(args: argparse.Namespace) -> int:
    path = _index_path(args.index)
    if not path.exists():
        print(f"no index at {path}; run `docsqa ingest <dir>` first", file=sys.stderr)
        return 1
    index = Index.load(path)
    try:
        answer = ask(index, args.question, get_provider(args.provider), k=args.k)
    except ProviderError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps(to_response(answer).model_dump(), indent=2))
        return 0
    print(answer.text)
    if answer.citations:
        print("\nSources:")
        for p in answer.citations:
            heading = f"  ({p.chunk.heading})" if p.chunk.heading else ""
            print(f"  [{p.number}] {p.chunk.location}{heading}")
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    from .api import create_app

    app = create_app(index_path=_index_path(args.index))
    uvicorn.run(app, host=args.host, port=args.port)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="docsqa", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("ingest", help="index .md, .txt and .pdf files")
    p.add_argument("paths", nargs="+", help="files or directories")
    p.add_argument("--index", help=f"index file (default {DEFAULT_INDEX_PATH})")
    p.add_argument("--max-words", type=int, default=120, help="words per chunk")
    p.set_defaults(func=cmd_ingest)

    p = sub.add_parser("ask", help="ask a question")
    p.add_argument("question")
    p.add_argument("--index")
    p.add_argument("-k", type=int, default=4, help="passages to retrieve")
    p.add_argument("--provider", choices=["auto", "anthropic", "mock"])
    p.add_argument("--json", action="store_true", help="print JSON")
    p.set_defaults(func=cmd_ask)

    p = sub.add_parser("serve", help="run the HTTP API")
    p.add_argument("--index")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.set_defaults(func=cmd_serve)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return int(args.func(args))
    except (FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
