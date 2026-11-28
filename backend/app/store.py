"""Vector store on PostgreSQL with the pgvector extension.

Everything lives in one schema (default `docqa`), so the same PostgreSQL
database can be shared with other applications, each in its own schema.

All data is scoped by a session id so visitors to a public demo never see
each other's uploads, and documents older than the retention period are
deleted by `purge_expired`.
"""

import json
from dataclasses import dataclass
from datetime import UTC, datetime

from psycopg import errors, sql
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

from .chunking import Chunk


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


def _vector(values: list[float]) -> str:
    """pgvector's text form, e.g. "[0.1,0.2]"; cast with ::vector in SQL."""
    return "[" + ",".join(f"{v:.7g}" for v in values) + "]"


class VectorStore:
    def __init__(self, database_url: str, dim: int, schema: str = "docqa") -> None:
        self._schema = sql.Identifier(schema)
        self._pool = ConnectionPool(
            database_url,
            min_size=1,
            max_size=4,
            open=True,
            kwargs={"row_factory": dict_row},
        )
        self._migrate(schema, dim)

    def close(self) -> None:
        self._pool.close()

    def _q(self, query: str) -> sql.Composed:
        """Fill `{s}` in a query with the schema name, safely quoted."""
        return sql.SQL(query).format(s=self._schema)

    def _migrate(self, schema: str, dim: int) -> None:
        with self._pool.connection() as conn:
            try:
                conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
            except errors.InsufficientPrivilege as exc:
                raise RuntimeError(
                    "The pgvector extension is not installed in this database and "
                    "this user may not create it. Ask a database administrator to "
                    "run: CREATE EXTENSION vector;"
                ) from exc
            conn.execute(self._q("CREATE SCHEMA IF NOT EXISTS {s}"))
            conn.execute(
                self._q(
                    """
                    CREATE TABLE IF NOT EXISTS {s}.documents (
                        id          text PRIMARY KEY,
                        session_id  text NOT NULL,
                        filename    text NOT NULL,
                        pages       integer NOT NULL,
                        chunks      integer NOT NULL,
                        uploaded_at timestamptz NOT NULL
                    )
                    """
                )
            )
            conn.execute(
                sql.SQL(
                    """
                    CREATE TABLE IF NOT EXISTS {s}.chunks (
                        document_id text NOT NULL
                            REFERENCES {s}.documents (id) ON DELETE CASCADE,
                        chunk_index integer NOT NULL,
                        session_id  text NOT NULL,
                        page        integer NOT NULL,
                        sentences   jsonb NOT NULL,
                        headings    jsonb NOT NULL,
                        embedding   vector({dim}) NOT NULL,
                        PRIMARY KEY (document_id, chunk_index)
                    )
                    """
                ).format(s=self._schema, dim=sql.Literal(dim))
            )
            # Searches always filter by session, which keeps the candidate set
            # small enough for an exact scan. Add an HNSW index on `embedding`
            # if a single session ever holds a very large number of chunks.
            conn.execute(
                self._q(
                    "CREATE INDEX IF NOT EXISTS documents_session_idx "
                    "ON {s}.documents (session_id)"
                )
            )
            conn.execute(
                self._q(
                    "CREATE INDEX IF NOT EXISTS chunks_session_idx "
                    "ON {s}.chunks (session_id)"
                )
            )
            existing = conn.execute(
                "SELECT atttypmod AS dim FROM pg_attribute "
                "WHERE attrelid = %s::regclass AND attname = 'embedding'",
                (f'"{schema}".chunks',),
            ).fetchone()["dim"]
        if existing != dim:
            raise RuntimeError(
                f"Schema {schema!r} stores {existing}-dimensional vectors but the "
                f"configured embedding model produces {dim}. Use a new DB_SCHEMA "
                "or drop the old tables."
            )

    def add_document(
        self,
        session_id: str,
        document: Document,
        chunks: list[Chunk],
        vectors: list[list[float]],
    ) -> None:
        rows = [
            (
                document.id,
                chunk.index,
                session_id,
                chunk.page,
                json.dumps(chunk.sentences),
                json.dumps(chunk.headings),
                _vector(vector),
            )
            for chunk, vector in zip(chunks, vectors, strict=True)
        ]
        # One transaction: a document is stored with all its chunks or not at all.
        with self._pool.connection() as conn:
            conn.execute(
                self._q(
                    "INSERT INTO {s}.documents "
                    "(id, session_id, filename, pages, chunks, uploaded_at) "
                    "VALUES (%s, %s, %s, %s, %s, %s)"
                ),
                (
                    document.id,
                    session_id,
                    document.filename,
                    document.pages,
                    document.chunks,
                    document.uploaded_at,
                ),
            )
            with conn.cursor() as cursor:
                cursor.executemany(
                    self._q(
                        "INSERT INTO {s}.chunks (document_id, chunk_index, session_id, "
                        "page, sentences, headings, embedding) "
                        "VALUES (%s, %s, %s, %s, %s, %s, %s::vector)"
                    ),
                    rows,
                )

    def list_documents(self, session_id: str) -> list[Document]:
        with self._pool.connection() as conn:
            rows = conn.execute(
                self._q(
                    "SELECT id, filename, pages, chunks, uploaded_at "
                    "FROM {s}.documents WHERE session_id = %s ORDER BY uploaded_at, id"
                ),
                (session_id,),
            ).fetchall()
        return [
            Document(
                id=row["id"],
                filename=row["filename"],
                pages=row["pages"],
                chunks=row["chunks"],
                uploaded_at=row["uploaded_at"].astimezone(UTC).isoformat(timespec="seconds"),
            )
            for row in rows
        ]

    def delete_document(self, session_id: str, doc_id: str) -> bool:
        with self._pool.connection() as conn:
            deleted = conn.execute(
                self._q("DELETE FROM {s}.documents WHERE id = %s AND session_id = %s"),
                (doc_id, session_id),
            ).rowcount
        return deleted > 0

    def search(
        self,
        session_id: str,
        vector: list[float],
        limit: int,
        doc_ids: list[str] | None = None,
    ) -> list[Hit]:
        # `<=>` is cosine distance, so similarity is 1 minus it.
        query = (
            "SELECT c.document_id, d.filename, c.page, c.chunk_index, c.sentences, "
            "c.headings, 1 - (c.embedding <=> %(v)s::vector) AS score "
            "FROM {s}.chunks c JOIN {s}.documents d ON d.id = c.document_id "
            "WHERE c.session_id = %(session)s"
        )
        if doc_ids:
            query += " AND c.document_id = ANY(%(docs)s)"
        query += " ORDER BY c.embedding <=> %(v)s::vector LIMIT %(limit)s"
        with self._pool.connection() as conn:
            rows = conn.execute(
                self._q(query),
                {
                    "v": _vector(vector),
                    "session": session_id,
                    "docs": doc_ids,
                    "limit": limit,
                },
            ).fetchall()
        return [
            Hit(
                doc_id=row["document_id"],
                filename=row["filename"],
                page=row["page"],
                chunk_index=row["chunk_index"],
                sentences=row["sentences"],
                headings=row["headings"],
                score=float(row["score"]),
            )
            for row in rows
        ]

    def purge_expired(self, retention_hours: float, now: datetime | None = None) -> int:
        """Delete documents (and their chunks) older than the retention period."""
        cutoff_from = now or datetime.now(UTC)
        with self._pool.connection() as conn:
            return conn.execute(
                self._q(
                    "DELETE FROM {s}.documents "
                    "WHERE uploaded_at < %s - make_interval(secs => %s)"
                ),
                (cutoff_from, retention_hours * 3600),
            ).rowcount
