# docsqa

Ask questions about your documents and get short answers with numbered citations that point to the exact file and lines (or PDF page) they came from.

```
$ docsqa ask "How long do I have to ask for a refund?"
Customers can ask for a full refund within 30 days of purchase [1]. Refunds are sent back to the original payment method within 5 business days [2].

Sources:
  [1] examples/docs/refunds.md:1-3  (Refund policy)
  [2] examples/docs/refunds.md:5-7  (How to request a refund)
```

(That output is from the offline mock answerer, which quotes the best matching sentences. With Claude the answer is written in its own words, cited the same way.)

It works offline out of the box (a deterministic mock answerer is used when no API key is set), and uses Claude through the Anthropic SDK when `ANTHROPIC_API_KEY` is available.

## Quick start

Requires Python 3.12+.

```bash
git clone https://github.com/malikabdullah-8841/docsqa.git
cd docsqa
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

docsqa ingest examples/docs
docsqa ask "Is shipping free?"
```

To get real answers from Claude:

```bash
export ANTHROPIC_API_KEY=...        # never commit this
docsqa ask "What does express shipping cost?"
```

### HTTP API

```bash
docsqa serve --port 8000
```

| Method | Path | Body | Returns |
|---|---|---|---|
| GET | `/health` | | status, document and chunk counts |
| GET | `/sources` | | indexed file names |
| POST | `/ask` | `{"question": "...", "k": 4}` | `answer` plus `citations` (number, source, location, heading, text, score) |
| POST | `/documents` | `{"documents": [{"source": "a.md", "text": "..."}]}` | adds or replaces documents and saves the index |

```bash
curl -s localhost:8000/ask -H 'content-type: application/json' \
  -d '{"question": "How do I turn on two-factor authentication?"}'
```

Interactive docs are served at `/docs`.

### Configuration

| Variable | Default | Meaning |
|---|---|---|
| `DOCSQA_INDEX` | `.docsqa/index.json` | where the index is stored |
| `DOCSQA_PROVIDER` | `auto` | `anthropic`, `mock`, or `auto` (Claude if a key is set, mock otherwise) |
| `DOCSQA_MODEL` | `claude-opus-5-5` | Claude model used by the `anthropic` provider |
| `ANTHROPIC_API_KEY` | | API key for Claude |

## How it works

1. **Ingest.** `.md`, `.markdown`, `.txt` and `.pdf` files are read and split into chunks of up to 120 words. Chunks follow paragraph boundaries, never cross a Markdown heading, and remember their file, line range and section heading. PDF text is extracted page by page with [pypdf](https://pypi.org/project/pypdf/); a chunk never spans two pages and is cited as `handbook.pdf p.4`. Scanned PDFs without a text layer are reported with a warning (there is no OCR).
2. **Retrieve.** Chunks are ranked with Okapi BM25 (a small dependency-free implementation in `bm25.py`). The section heading and file name are indexed with each chunk, which helps short sections match.
3. **Answer.** The top passages are numbered and sent to the model with instructions to answer only from them and cite each claim as `[n]`. If nothing matches, docsqa says so without calling the model.
4. **Resolve citations.** Citation markers are checked against the passages that were actually sent. Unknown numbers are removed, and the remaining ones are renumbered in order of first use so `[1]` is always the first source listed.

```
src/docsqa/
  chunking.py   paragraph and heading aware chunker
  pdf.py        PDF text extraction, page by page
  bm25.py       tokenizer and BM25 ranking
  index.py      loading files, search, save/load as JSON
  providers.py  Claude (Anthropic SDK) and offline mock providers
  answer.py     retrieval -> prompt -> citation resolution
  api.py        FastAPI app
  cli.py        ingest / ask / serve
```

## Development

```bash
pytest           # tests (no API key needed)
ruff check .     # lint
ruff format --check .
mypy             # strict type check
```

## Roadmap

- [x] Ingest .md/.txt, chunking, BM25 retrieval, answers with numbered citations, CLI and API
- [x] PDF ingestion, cited by page
- [ ] Simple web UI showing the answer and cited passages
- [ ] Eval set (questions with expected sources) and an eval command reporting hit rate
- [ ] Hybrid retrieval: BM25 plus optional embeddings
- [ ] Docker image

## License

MIT
