"""FastAPI application: document upload, retrieval and streaming chat."""

import asyncio
import json
import logging
import re
import time
import uuid
from collections import defaultdict, deque
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Any, Literal

import anthropic
from fastapi import Depends, FastAPI, Header, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .chunking import chunk_pages
from .config import Settings, get_settings
from .embeddings import Embedder, build_embedder
from .pdf import PdfError, extract_pages
from .rag import stream_answer
from .store import Document, VectorStore

logger = logging.getLogger("docqa")

SAMPLE_PDF = Path(__file__).resolve().parent.parent / "sample" / "sample-handbook.pdf"
_SESSION_ID = re.compile(r"^[A-Za-z0-9_-]{8,64}$")


class ChatTurn(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(max_length=20_000)


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2_000)
    history: list[ChatTurn] = Field(default_factory=list, max_length=20)
    document_ids: list[str] = Field(default_factory=list, max_length=20)


class RateLimiter:
    """In-memory sliding window. Enough for a single-instance demo."""

    def __init__(self, limit: int, window_seconds: int = 3600) -> None:
        self.limit = limit
        self.window = window_seconds
        self._events: dict[str, deque[float]] = defaultdict(deque)

    def check(self, key: str) -> bool:
        now = time.monotonic()
        events = self._events[key]
        while events and now - events[0] > self.window:
            events.popleft()
        if len(events) >= self.limit:
            return False
        events.append(now)
        return True


def memory_mb() -> int | None:
    """Resident memory of this process in MB (Linux only), for the health check."""
    try:
        with open("/proc/self/status") as status:
            for line in status:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) // 1024
    except OSError:
        pass
    return None


def sse(event: dict[str, Any]) -> str:
    return f"data: {json.dumps(event)}\n\n"


def create_app(
    settings: Settings | None = None,
    embedder: Embedder | None = None,
    store: VectorStore | None = None,
    llm: Any | None = None,
) -> FastAPI:
    """Build the app. Dependencies can be injected, which the tests rely on."""
    settings = settings or get_settings()
    embedder = embedder or build_embedder(settings)
    store = store or VectorStore(settings.database_url, embedder.dim, settings.db_schema)
    if llm is None and settings.anthropic_api_key:
        llm = anthropic.AsyncAnthropic(api_key=settings.anthropic_api_key)
    limiter = RateLimiter(settings.chat_limit_per_hour)

    async def purge_expired_documents() -> None:
        """Delete documents past the retention period, now and every 10 minutes."""
        while True:
            try:
                removed = await run_in_threadpool(
                    store.purge_expired, settings.retention_hours
                )
                if removed:
                    logger.info("Deleted %d expired document(s)", removed)
            except Exception:
                logger.exception("Could not delete expired documents")
            await asyncio.sleep(600)

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        task = (
            asyncio.create_task(purge_expired_documents())
            if settings.retention_hours > 0
            else None
        )
        yield
        if task:
            task.cancel()

    app = FastAPI(title="DocQA", version="1.1.0", lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origin_list,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    def session_id(x_session_id: Annotated[str, Header()] = "") -> str:
        if not _SESSION_ID.match(x_session_id):
            raise HTTPException(400, "Missing or invalid X-Session-Id header.")
        return x_session_id

    Session = Annotated[str, Depends(session_id)]

    def ingest(session: str, filename: str, data: bytes) -> Document:
        if len(store.list_documents(session)) >= settings.max_docs_per_session:
            raise HTTPException(
                409,
                f"You can keep up to {settings.max_docs_per_session} documents. "
                "Delete one to add another.",
            )
        try:
            pages = extract_pages(data, settings.max_pages)
        except PdfError as exc:
            raise HTTPException(422, str(exc)) from exc
        chunks = chunk_pages(pages, settings.chunk_chars)
        vectors = embedder.embed_documents([c.text for c in chunks])
        document = Document(
            id=uuid.uuid4().hex,
            filename=filename,
            pages=len(pages),
            chunks=len(chunks),
            uploaded_at=datetime.now(UTC).isoformat(timespec="seconds"),
        )
        store.add_document(session, document, chunks, vectors)
        return document

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "llm_configured": llm is not None,
            "model": settings.anthropic_model,
            "embeddings": embedder.name,
            "memory_mb": memory_mb(),
            "limits": {
                "max_upload_mb": settings.max_upload_mb,
                "max_pages": settings.max_pages,
                "max_docs": settings.max_docs_per_session,
                "retention_hours": settings.retention_hours,
            },
        }

    @app.get("/api/documents")
    def list_documents(session: Session) -> list[dict[str, Any]]:
        return [asdict(d) for d in store.list_documents(session)]

    # Sync endpoints run in FastAPI's threadpool, which keeps CPU-bound PDF
    # parsing and embedding off the event loop.
    @app.post("/api/documents", status_code=201)
    def upload_document(file: UploadFile, session: Session) -> dict[str, Any]:
        limit = settings.max_upload_mb * 1024 * 1024
        data = file.file.read(limit + 1)
        if len(data) > limit:
            raise HTTPException(413, f"Files can be up to {settings.max_upload_mb} MB.")
        filename = Path(file.filename or "document.pdf").name[:120]
        return asdict(ingest(session, filename, data))

    @app.post("/api/documents/sample", status_code=201)
    def add_sample_document(session: Session) -> dict[str, Any]:
        for document in store.list_documents(session):
            if document.filename == SAMPLE_PDF.name:
                return asdict(document)
        if not SAMPLE_PDF.exists():
            raise HTTPException(404, "The sample document is not available.")
        return asdict(ingest(session, SAMPLE_PDF.name, SAMPLE_PDF.read_bytes()))

    @app.delete("/api/documents/{doc_id}", status_code=204)
    def delete_document(doc_id: str, session: Session) -> None:
        if not store.delete_document(session, doc_id):
            raise HTTPException(404, "Document not found.")

    @app.post("/api/chat")
    async def chat(request: ChatRequest, session: Session) -> StreamingResponse:
        if llm is None:
            raise HTTPException(
                503, "The server has no ANTHROPIC_API_KEY configured, so chat is off."
            )
        if not limiter.check(session):
            raise HTTPException(
                429, "You have reached the hourly question limit for this demo."
            )
        question = request.question.strip()
        query_vector = await run_in_threadpool(embedder.embed_query, question)
        hits = await run_in_threadpool(
            store.search,
            session,
            query_vector,
            settings.top_k,
            request.document_ids or None,
        )
        if not hits:
            raise HTTPException(400, "Upload a document before asking a question.")

        async def events() -> AsyncIterator[str]:
            yield sse(
                {
                    "type": "sources",
                    "sources": [
                        {
                            "index": i,
                            "doc_id": hit.doc_id,
                            "filename": hit.filename,
                            "page": hit.page,
                            # The same list that is sent to Claude, so
                            # citation ranges index straight into it.
                            "sentences": hit.sentences,
                            "headings": hit.headings,
                            "score": round(hit.score, 4),
                        }
                        for i, hit in enumerate(hits)
                    ],
                }
            )
            try:
                async for event in stream_answer(
                    llm,
                    model=settings.anthropic_model,
                    max_tokens=settings.max_answer_tokens,
                    question=question,
                    history=[turn.model_dump() for turn in request.history],
                    hits=hits,
                ):
                    yield sse(event)
            except anthropic.APIStatusError as exc:
                logger.warning("Claude API error %s: %s", exc.status_code, exc.message)
                message = {
                    401: "The server's Anthropic API key was rejected.",
                    429: "The AI service is rate limited right now. Try again shortly.",
                    529: "The AI service is overloaded right now. Try again shortly.",
                }.get(exc.status_code, "The AI service returned an error.")
                yield sse({"type": "error", "message": message})
            except anthropic.APIError:
                logger.exception("Claude API connection error")
                yield sse(
                    {"type": "error", "message": "Could not reach the AI service."}
                )

        return StreamingResponse(
            events(),
            media_type="text/event-stream",
            # Stop proxies from buffering the stream.
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    # Serve the built frontend when present (the production Docker image).
    static_dir = Path(settings.static_dir)
    if static_dir.is_dir():
        app.mount("/", StaticFiles(directory=static_dir, html=True), name="frontend")

    return app
