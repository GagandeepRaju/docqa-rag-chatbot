import uuid
from datetime import UTC, datetime, timedelta

import pytest

from app.chunking import Chunk
from app.embeddings import HashEmbedder
from app.store import Document

from .conftest import new_store

EMBEDDER = HashEmbedder()
CHUNKS = [
    Chunk(0, 1, ("Time off", "Parental leave is 16 weeks."), headings=(0,)),
    Chunk(1, 1, ("Laptops are encrypted.",)),
]


def document(doc_id: str, uploaded_at: datetime) -> Document:
    return Document(
        id=doc_id,
        filename=f"{doc_id}.pdf",
        pages=1,
        chunks=len(CHUNKS),
        uploaded_at=uploaded_at.isoformat(timespec="seconds"),
    )


def add(store, session: str, doc: Document) -> None:
    store.add_document(session, doc, CHUNKS, EMBEDDER.embed_documents([c.text for c in CHUNKS]))


def test_documents_round_trip_and_search_ranks_by_similarity():
    store = new_store()
    doc = document("doc1", datetime(2026, 1, 1, tzinfo=UTC))
    add(store, "session-1", doc)

    assert store.list_documents("session-1") == [doc]
    hits = store.search("session-1", EMBEDDER.embed_query("laptop encryption"), limit=2)
    assert hits[0].sentences == ["Laptops are encrypted."]
    assert hits[0].score > hits[1].score
    assert hits[1].sentences == ["Time off", "Parental leave is 16 weeks."]
    assert hits[1].headings == [0]
    assert hits[1].filename == "doc1.pdf"
    # Another session sees nothing and cannot delete the document.
    assert store.search("someone-else", EMBEDDER.embed_query("laptop"), limit=2) == []
    assert store.delete_document("someone-else", "doc1") is False
    assert store.delete_document("session-1", "doc1") is True
    assert store.search("session-1", EMBEDDER.embed_query("laptop"), limit=2) == []


def test_search_can_be_limited_to_chosen_documents():
    store = new_store()
    now = datetime.now(UTC)
    add(store, "s", document("a", now))
    add(store, "s", document("b", now))
    hits = store.search("s", EMBEDDER.embed_query("laptop"), limit=10, doc_ids=["b"])
    assert {h.doc_id for h in hits} == {"b"}


def test_expired_documents_and_their_chunks_are_purged():
    store = new_store()
    now = datetime(2026, 6, 2, 12, 0, tzinfo=UTC)
    add(store, "s", document("old", now - timedelta(hours=25)))
    add(store, "s", document("fresh", now - timedelta(hours=23)))

    assert store.purge_expired(24, now=now) == 1
    assert [d.id for d in store.list_documents("s")] == ["fresh"]
    hits = store.search("s", EMBEDDER.embed_query("laptop"), limit=10)
    assert {h.doc_id for h in hits} == {"fresh"}
    assert store.purge_expired(24, now=now) == 0


def test_two_schemas_in_one_database_do_not_mix():
    first, second = new_store(), new_store()
    add(first, "s", document("only-in-first", datetime.now(UTC)))
    assert second.list_documents("s") == []
    assert len(first.list_documents("s")) == 1


def test_changing_embedding_size_is_reported_clearly():
    schema = f"test_dim_{uuid.uuid4().hex[:8]}"
    new_store(dim=256, schema=schema)
    with pytest.raises(RuntimeError, match="256-dimensional"):
        new_store(dim=384, schema=schema)
