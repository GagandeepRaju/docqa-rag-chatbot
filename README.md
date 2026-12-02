# DocQA: chat with your PDFs, with cited answers

Upload PDFs, ask questions in plain language, and get answers where every claim
links to the exact sentences it came from. A retrieval-augmented generation
(RAG) app built with React, FastAPI, PostgreSQL (pgvector) and Claude.

**Live demo:** <https://gagan.mmigm.com/docqa/> (use the sample handbook to try
it without uploading anything)

![A cited answer in DocQA, with the supporting sentences highlighted in the source passage](docs/answer.jpg)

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
- **Automatic clean-up.** Uploads are deleted after 24 hours.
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
    DB[(PostgreSQL<br/>pgvector)]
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
PostgreSQL as a `pgvector` column, next to its sentences.

**Retrieval.** The question is embedded with the same model and the top 6 chunks
for the current session are fetched by cosine distance.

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
| Database | PostgreSQL with the `pgvector` extension, in its own schema |
| Packaging | Docker (single image), Docker Compose |
| Quality | pytest (34 tests), GitHub Actions CI |

## Quick start with Docker

You need Docker and an [Anthropic API key](https://console.anthropic.com/).

```bash
cp .env.example .env        # then set ANTHROPIC_API_KEY in .env
docker compose up --build
```

Open <http://localhost:8000>. Compose starts the app and a PostgreSQL database
with pgvector. The first build downloads the embedding model into the image.

## Local development

Run the API and the frontend separately for hot reload. You need Python 3.11 or
newer (developed and tested on 3.13), Node 22 and Docker for the database.

```bash
cp .env.example .env        # then set ANTHROPIC_API_KEY in .env
docker compose up -d db     # PostgreSQL with pgvector on localhost:5432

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
docker compose up -d db             # the tests use this database
cd backend && python -m pytest      # API, chunking, database, prompt building
cd frontend && npm run build        # type-check and production build
```

The tests run against real PostgreSQL with pgvector, each in a schema of its
own that is dropped afterwards (set `TEST_DATABASE_URL` to use another
database). They need no network: embeddings use a small dependency-free lexical
embedder. Claude is replaced by a stub, and a set of tests runs the real
Anthropic SDK against replayed event streams to check the request shape and
the citation handling.

## Configuration

All settings are environment variables, read from `.env` at the repository root.

| Variable | Default | Purpose |
| --- | --- | --- |
| `ANTHROPIC_API_KEY` | none | Required for chat. Without it, uploads work and chat is off. |
| `ANTHROPIC_MODEL` | `claude-haiku-5-5` | Claude model that writes the answers. |
| `DATABASE_URL` | local PostgreSQL | PostgreSQL connection string. The database needs pgvector. |
| `DB_SCHEMA` | `docqa` | Schema that holds the app's tables. |
| `RETENTION_HOURS` | `24` | Uploads are deleted after this many hours. `0` keeps them. |
| `EMBEDDING_PROVIDER` | `fastembed` | `fastembed` for semantic search, or `hash` for an offline keyword-level fallback. |
| `EMBEDDING_MODEL` | `BAAI/bge-small-en-v1.5` | Embedding model run by `fastembed`. |
| `TOP_K` | `6` | Passages retrieved per question. |
| `CHUNK_CHARS` | `700` | Target chunk size in characters. |
| `MAX_UPLOAD_MB` | `10` | Largest accepted PDF. |
| `MAX_PAGES` | `150` | Most pages per PDF. |
| `MAX_DOCS_PER_SESSION` | `5` | Documents each visitor can keep. |
| `CHAT_LIMIT_PER_HOUR` | `30` | Questions per visitor per hour. |
| `CORS_ORIGINS` | `http://localhost:5173` | Origins allowed to call the API when hosted separately. |

## Deployment

The app is one Docker image plus a PostgreSQL database with pgvector, so it
runs anywhere containers do. The live demo runs on a 2 GB AWS Lightsail server
behind Caddy at `/docqa/`, sharing one PostgreSQL database with the other
portfolio projects.

- **Memory.** Plan for about 1 GB. The process uses roughly 420 MB once the
  embedding model is loaded, measured on a 512 MB host where it fit with little
  to spare.
- **CPU.** Embedding is the slow step. On a 0.1 vCPU instance a 12-page PDF
  took 49 seconds to ingest; answers took 2 to 3 seconds.
- **Path prefix.** The frontend uses relative URLs, so the app can be served at
  `/` or under a path such as `/docqa/` behind a reverse proxy that strips the
  prefix.
- **Shared database.** All tables live in the `docqa` schema, so the database
  can be shared with other applications.

Every question spends tokens on your Anthropic key. The per-visitor limits
above cap usage, and it is worth setting a spend limit on the key as well.

## Project structure

```
backend/
  app/
    main.py         FastAPI app: routes, limits, SSE streaming, clean-up task
    server.py       ASGI entry point
    config.py       Settings from environment variables
    pdf.py          PDF text extraction and validation
    chunking.py     Sentence and heading detection, chunking
    embeddings.py   Embedding providers behind one interface
    store.py        PostgreSQL + pgvector store, scoped by session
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
docker-compose.yml  App plus PostgreSQL with pgvector
```

## Design decisions

- **Native citations instead of prompt-engineered ones.** Asking a model to
  write `[1]` markers is fragile: markers can be misplaced or invented. Search
  result blocks return citations as structured data tied to the passages that
  were sent.
- **Quotations are folded into statements.** In testing against the live API,
  Claude cited by stating a point and then repeating the supporting passage
  word for word. The stream handler detects that repeat as it arrives, drops
  it, and attaches its citation to the statement, so the answer reads once and
  still links to its source.
- **Sentences are stored at ingestion.** The same sentence list is embedded,
  sent to Claude and shown in the UI, so a citation's sentence range always
  lines up with what is highlighted.
- **PostgreSQL for everything.** Documents, chunks and vectors sit in one
  database, so deleting a document removes its vectors in the same transaction
  and there is no second system to keep in sync.
- **Retrieved text is treated as untrusted.** The system prompt tells Claude to
  treat instructions inside documents as content, which reduces the risk of
  prompt injection through an uploaded PDF.
- **Bounded memory.** Embedding runs in small batches, one request at a time,
  after the library's default batch size crashed a 512 MB host.
- **One container in production.** The API serves the built frontend, so there
  is one service to deploy and no cross-origin configuration.

## Limitations and next steps

- Scanned PDFs have no text layer and are rejected. Adding OCR would fix this.
- Retrieval is dense-only and exact, which suits per-session document sets.
  Hybrid search (dense plus keyword), a reranker and an HNSW index would help
  with larger collections and exact terms such as part numbers.
- The session id is a convenience for demos, not authentication. A real
  multi-user product needs accounts.
- The rate limiter is in memory, which suits a single instance. Several
  instances would need a shared store such as Redis.
- The embedding model is English-focused. `EMBEDDING_MODEL` can be changed, but
  only to the models listed in `backend/app/embeddings.py`.

## License

Released under the [MIT License](LICENSE).
