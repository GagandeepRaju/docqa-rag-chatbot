# DocQA: chat with your PDFs, with cited answers

Upload PDFs, ask questions in plain language, and get answers where every claim
links to the exact sentences it came from. A retrieval-augmented generation
(RAG) app built with React, FastAPI, Qdrant and Claude.

![DocQA welcome screen](docs/welcome.png)

## Features

- **Sentence-level citations.** Each answer carries numbered citations. Selecting
  one opens the source passage with the supporting sentences highlighted, plus
  the file name and page number.
- **Streaming answers.** Text and citations arrive token by token over
  server-sent events.
- **Grounded by design.** Claude is instructed to answer only from the retrieved
  passages and to say so when the documents do not contain the answer.
- **Follow-up questions.** Earlier turns are sent with each new question.
- **Private sessions.** Each browser gets its own document space, so visitors to
  a public demo never see each other's uploads.
- **Demo-safe limits.** Configurable caps on file size, page count, documents per
  session and questions per hour keep API costs predictable.
- **One-click sample.** A bundled sample handbook lets visitors try the app
  without uploading anything.

## How it works

```mermaid
flowchart LR
    UI[React app]
    subgraph API[FastAPI]
        Ingest[Ingest<br/>extract, chunk, embed]
        Chat[Chat<br/>embed question, search, stream]
    end
    DB[(Qdrant)]
    LLM[Claude API]

    UI -- PDF upload --> Ingest --> DB
    UI -- question --> Chat
    Chat -- top-k vector search --> DB
    Chat -- passages + question --> LLM
    LLM -- text + citations --> Chat
    Chat -- server-sent events --> UI
```

**Ingestion.** `pypdf` extracts the text of each page. Pages are split into
sentences, with headings detected and kept as their own units, then packed into
chunks of about 700 characters. Chunks never cross a page boundary, so each one
maps to a single page number. Each chunk is embedded locally with
`BAAI/bge-small-en-v1.5` (via `fastembed`, no API key needed) and stored in
Qdrant along with its sentences.

**Retrieval.** The question is embedded with the same model and the top 6 chunks
for the current session are fetched by cosine similarity.

**Generation.** The chunks are sent to Claude as
[search result content blocks](https://platform.claude.com/docs/en/build-with-claude/search-results)
with citations enabled, one text block per sentence. Claude returns structured
citations that point at specific sentences, so the app never has to parse
`[1]`-style markers out of free text, and a citation can only refer to text
that was really retrieved.

## Tech stack

| Layer | Technology |
| --- | --- |
| Frontend | React 19, TypeScript, Vite, plain CSS |
| Backend | Python 3.13, FastAPI, Pydantic |
| LLM | Claude (Anthropic API) with native citations and streaming |
| Embeddings | `fastembed` running `BAAI/bge-small-en-v1.5` locally |
| Vector database | Qdrant: embedded mode locally, Qdrant server or Cloud in production |
| Packaging | Docker (single image), Docker Compose, Render Blueprint |
| Quality | pytest (26 tests), GitHub Actions CI |

## Quick start with Docker

You need Docker and an [Anthropic API key](https://console.anthropic.com/).

```bash
cp .env.example .env        # then set ANTHROPIC_API_KEY in .env
docker compose up --build
```

Open <http://localhost:8000>. The first build downloads the embedding model
into the image.

## Local development

Run the API and the frontend separately for hot reload. You need Python 3.11 or
newer (developed and tested on 3.13) and Node 22.

```bash
cp .env.example .env        # then set ANTHROPIC_API_KEY in .env

# Terminal 1: API on http://localhost:8000
cd backend
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
uvicorn app.server:app --reload

# Terminal 2: frontend on http://localhost:5173
cd frontend
npm install
npm run dev
```

The Vite dev server proxies `/api` to the API. The embedding model is
downloaded the first time a document is added.

### Tests

```bash
cd backend && python -m pytest      # API, chunking, vector store, prompt building
cd frontend && npm run build        # type-check and production build
```

The tests run offline: Qdrant runs in memory and embeddings use a small
dependency-free lexical embedder. Claude is replaced by a stub, and one test
runs the real Anthropic SDK against a replayed event stream to check the
request shape and citation parsing.

## Configuration

All settings are environment variables, read from `.env` at the repository root.

| Variable | Default | Purpose |
| --- | --- | --- |
| `ANTHROPIC_API_KEY` | none | Required for chat. Without it, uploads work and chat is off. |
| `ANTHROPIC_MODEL` | `claude-haiku-5-5` | Claude model that writes the answers. |
| `QDRANT_URL` | empty | Qdrant server or Cloud URL. Empty uses embedded on-disk mode. |
| `QDRANT_API_KEY` | empty | API key for Qdrant Cloud. |
| `QDRANT_PATH` | `./data/qdrant` | Data folder for embedded mode. |
| `EMBEDDING_PROVIDER` | `fastembed` | `fastembed` for semantic search, or `hash` for an offline keyword-level fallback. |
| `EMBEDDING_MODEL` | `BAAI/bge-small-en-v1.5` | Embedding model run by `fastembed`. |
| `TOP_K` | `6` | Passages retrieved per question. |
| `CHUNK_CHARS` | `700` | Target chunk size in characters. |
| `MAX_UPLOAD_MB` | `10` | Largest accepted PDF. |
| `MAX_PAGES` | `150` | Most pages per PDF. |
| `MAX_DOCS_PER_SESSION` | `5` | Documents each visitor can keep. |
| `CHAT_LIMIT_PER_HOUR` | `30` | Questions per visitor per hour. |
| `CORS_ORIGINS` | `http://localhost:5173` | Origins allowed to call the API when hosted separately. |

## Deploy to Render

The repository includes a [Render Blueprint](render.yaml) that runs the Docker
image as a single free web service.

1. Push this repository to GitHub.
2. In the Render dashboard choose **New > Blueprint** and select the repository.
3. Enter your `ANTHROPIC_API_KEY` when prompted. Leave the Qdrant variables
   empty, or fill them in to use Qdrant Cloud.
4. Deploy, then open the service's `onrender.com` URL.

Things to know about the free plan:

- The service sleeps after 15 minutes without traffic, and the next visit takes
  about a minute to wake it.
- There is no persistent disk, so with embedded Qdrant every restart clears
  uploaded documents. For a demo that is usually fine. Set `QDRANT_URL` and
  `QDRANT_API_KEY` to a Qdrant Cloud cluster to keep them.
- The instance has 512 MB of RAM. The embedding model is small, but if the
  service is stopped for exceeding memory, move to a larger instance.

Every question spends tokens on your Anthropic key. The per-visitor limits
above cap usage, and it is worth setting a spend limit on the key as well.

## Project structure

```
backend/
  app/
    main.py         FastAPI app: routes, limits, SSE streaming
    server.py       ASGI entry point
    config.py       Settings from environment variables
    pdf.py          PDF text extraction and validation
    chunking.py     Sentence and heading detection, chunking
    embeddings.py   Embedding providers behind one interface
    store.py        Qdrant vector store, scoped by session
    rag.py          Prompt building and streamed, cited answers
  sample/           Sample PDF and the script that generates it
  tests/
frontend/
  src/
    App.tsx         State, upload, chat stream handling
    api.ts          API client and SSE parser
    components/     Answer, SourcePanel, Documents
    styles.css
Dockerfile          Multi-stage build: frontend, then API serving it
docker-compose.yml
render.yaml         Render Blueprint
```

## Design decisions

- **Native citations instead of prompt-engineered ones.** Asking a model to
  write `[1]` markers is fragile: markers can be misplaced or invented. Search
  result blocks return citations as structured data tied to the passages that
  were sent.
- **Sentences are stored at ingestion.** The same sentence list is embedded,
  sent to Claude and shown in the UI, so a citation's sentence range always
  lines up with what is highlighted.
- **Qdrant is the only data store.** Document metadata lives on the chunk
  payloads, so there is no second database to keep in sync, and moving from
  embedded mode to Qdrant Cloud is a configuration change.
- **Retrieved text is treated as untrusted.** The system prompt tells Claude to
  treat instructions inside documents as content, which reduces the risk of
  prompt injection through an uploaded PDF.
- **One container in production.** The API serves the built frontend, so there
  is one service to deploy and no cross-origin configuration.

## Limitations and next steps

- Scanned PDFs have no text layer and are rejected. Adding OCR would fix this.
- Retrieval is dense-only. Hybrid search (dense plus keyword) and a reranker
  would improve recall on exact terms such as part numbers.
- The session id is a convenience for demos, not authentication. A real
  multi-user product needs accounts.
- The rate limiter is in memory, which suits a single instance. Several
  instances would need a shared store such as Redis.
- The embedding model is English-focused. `EMBEDDING_MODEL` can be changed, but
  only to the models listed in `backend/app/embeddings.py`.
