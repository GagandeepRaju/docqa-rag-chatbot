"""Vector store backed by Qdrant.

Every chunk is one Qdrant point. Document metadata is denormalised onto the
chunk payloads, so Qdrant is the single source of truth: listing a session's
documents is a filtered scroll over each document's first chunk. That keeps
the app correct on hosts with an ephemeral disk when Qdrant Cloud is used.

All data is scoped by a session id so visitors to a public demo never see
each other's uploads.
"""

import threading
import uuid
from dataclasses import asdict, dataclass

from qdrant_client import QdrantClient, models

from .chunking import Chunk
from .config import Settings


@dataclass(frozen=True)
class Document:
    id: str
    filename: str
    pages: int
    chunks: int
    uploaded_at: str


@dataclass(frozen=True)
class Hit:
    doc_id: str
    filename: str
    page: int
    chunk_index: int
    sentences: list[str]  # the citable units of the chunk, in reading order
    headings: list[int]  # positions in `sentences` that are headings
    score: float


def build_client(settings: Settings) -> QdrantClient:
    if settings.qdrant_url:
        return QdrantClient(
            url=settings.qdrant_url, api_key=settings.qdrant_api_key or None
        )
    if settings.qdrant_path == ":memory:":
        return QdrantClient(":memory:")
    return QdrantClient(path=settings.qdrant_path)


class VectorStore:
    def __init__(
        self,
        client: QdrantClient,
        collection: str,
        dim: int,
        create_indexes: bool = False,
    ) -> None:
        self._client = client
        self._collection = collection
        # Embedded Qdrant is not safe for concurrent use from several threads.
        self._lock = threading.Lock()
        self._ensure_collection(dim, create_indexes)

    def _ensure_collection(self, dim: int, create_indexes: bool) -> None:
        if self._client.collection_exists(self._collection):
            existing = self._client.get_collection(
                self._collection
            ).config.params.vectors.size
            if existing != dim:
                raise RuntimeError(
                    f"Collection {self._collection!r} stores {existing}-dimensional "
                    f"vectors but the configured embedding model produces {dim}. "
                    "Use a new COLLECTION name or delete the old data."
                )
            return
        self._client.create_collection(
            self._collection,
            vectors_config=models.VectorParams(
                size=dim, distance=models.Distance.COSINE
            ),
        )
        # Payload indexes make filtered search fast on a Qdrant server and are
        # required by clusters running in strict mode. Embedded mode ignores
        # them, so they are only requested for a remote Qdrant.
        if create_indexes:
            for field, schema in (
                ("session_id", models.PayloadSchemaType.KEYWORD),
                ("doc_id", models.PayloadSchemaType.KEYWORD),
                ("chunk_index", models.PayloadSchemaType.INTEGER),
            ):
                self._client.create_payload_index(
                    self._collection, field_name=field, field_schema=schema
                )

    @staticmethod
    def _match(key: str, value) -> models.FieldCondition:
        return models.FieldCondition(key=key, match=models.MatchValue(value=value))

    def add_document(
        self,
        session_id: str,
        document: Document,
        chunks: list[Chunk],
        vectors: list[list[float]],
    ) -> None:
        points = [
            models.PointStruct(
                id=str(uuid.uuid4()),
                vector=vector,
                payload={
                    "session_id": session_id,
                    "doc_id": document.id,
                    "chunk_index": chunk.index,
                    "page": chunk.page,
                    "sentences": list(chunk.sentences),
                    "headings": list(chunk.headings),
                    "document": asdict(document),
                },
            )
            for chunk, vector in zip(chunks, vectors, strict=True)
        ]
        with self._lock:
            for start in range(0, len(points), 128):
                self._client.upsert(self._collection, points=points[start : start + 128])

    def list_documents(self, session_id: str) -> list[Document]:
        scroll_filter = models.Filter(
            must=[self._match("session_id", session_id), self._match("chunk_index", 0)]
        )
        documents: list[Document] = []
        offset = None
        with self._lock:
            while True:
                points, offset = self._client.scroll(
                    self._collection,
                    scroll_filter=scroll_filter,
                    limit=64,
                    offset=offset,
                    with_payload=True,
                )
                documents += [Document(**p.payload["document"]) for p in points]
                if offset is None:
                    break
        return sorted(documents, key=lambda d: d.uploaded_at)

    def delete_document(self, session_id: str, doc_id: str) -> bool:
        selector = models.Filter(
            must=[self._match("session_id", session_id), self._match("doc_id", doc_id)]
        )
        with self._lock:
            found = self._client.count(
                self._collection, count_filter=selector, exact=True
            ).count
            if found:
                self._client.delete(
                    self._collection,
                    points_selector=models.FilterSelector(filter=selector),
                )
        return bool(found)

    def search(
        self,
        session_id: str,
        vector: list[float],
        limit: int,
        doc_ids: list[str] | None = None,
    ) -> list[Hit]:
        must: list[models.Condition] = [self._match("session_id", session_id)]
        if doc_ids:
            must.append(
                models.FieldCondition(key="doc_id", match=models.MatchAny(any=doc_ids))
            )
        with self._lock:
            result = self._client.query_points(
                self._collection,
                query=vector,
                query_filter=models.Filter(must=must),
                limit=limit,
                with_payload=True,
            )
        return [
            Hit(
                doc_id=p.payload["doc_id"],
                filename=p.payload["document"]["filename"],
                page=p.payload["page"],
                chunk_index=p.payload["chunk_index"],
                sentences=p.payload["sentences"],
                headings=p.payload["headings"],
                score=float(p.score),
            )
            for p in result.points
        ]
