import pytest
from qdrant_client import QdrantClient

from app.chunking import Chunk
from app.embeddings import HashEmbedder
from app.store import Document, VectorStore

DOC = Document(
    id="doc1", filename="a.pdf", pages=1, chunks=2, uploaded_at="2026-01-01T00:00:00+00:00"
)
CHUNKS = [
    Chunk(0, 1, ("Time off", "Parental leave is 16 weeks."), headings=(0,)),
    Chunk(1, 1, ("Laptops are encrypted.",)),
]


def test_data_persists_on_disk_and_search_ranks_by_similarity(tmp_path):
    embedder = HashEmbedder()
    client = QdrantClient(path=str(tmp_path))
    store = VectorStore(client, "chunks", embedder.dim)
    store.add_document("session-1", DOC, CHUNKS, embedder.embed_documents([c.text for c in CHUNKS]))
    client.close()

    reopened = VectorStore(QdrantClient(path=str(tmp_path)), "chunks", embedder.dim)
    assert reopened.list_documents("session-1") == [DOC]
    hits = reopened.search("session-1", embedder.embed_query("laptop encryption"), limit=2)
    assert hits[0].sentences == ["Laptops are encrypted."]
    assert hits[1].sentences == ["Time off", "Parental leave is 16 weeks."]
    assert hits[1].headings == [0]
    assert hits[0].score > hits[1].score
    assert reopened.search("someone-else", embedder.embed_query("laptop"), limit=2) == []


def test_changing_embedding_size_is_reported_clearly(tmp_path):
    client = QdrantClient(path=str(tmp_path))
    VectorStore(client, "chunks", dim=256)
    with pytest.raises(RuntimeError, match="256-dimensional"):
        VectorStore(client, "chunks", dim=384)
