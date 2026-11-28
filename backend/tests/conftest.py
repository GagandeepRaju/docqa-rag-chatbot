"""Shared fixtures: the real app wired to offline stand-ins.

- Embeddings use the dependency-free HashEmbedder (no model download).
- Qdrant runs in memory.
- Claude is replaced by FakeLLM, which emits real Anthropic SDK event objects
  so the streaming code is exercised against the SDK's actual types.
"""

from types import SimpleNamespace

import pytest
from anthropic.types import (
    CitationsDelta,
    CitationsSearchResultLocation,
    RawContentBlockDeltaEvent,
    TextDelta,
)
from fastapi.testclient import TestClient
from qdrant_client import QdrantClient

from app.config import Settings
from app.embeddings import HashEmbedder
from app.main import SAMPLE_PDF, create_app
from app.store import VectorStore


def text_event(index: int, text: str) -> RawContentBlockDeltaEvent:
    return RawContentBlockDeltaEvent(
        type="content_block_delta",
        index=index,
        delta=TextDelta(type="text_delta", text=text),
    )


def citation_event(index: int, source: int, cited: str) -> RawContentBlockDeltaEvent:
    return RawContentBlockDeltaEvent(
        type="content_block_delta",
        index=index,
        delta=CitationsDelta(
            type="citations_delta",
            citation=CitationsSearchResultLocation(
                type="search_result_location",
                cited_text=cited,
                source="doc://x/chunk/0",
                title="sample (page 1)",
                search_result_index=source,
                start_block_index=0,
                end_block_index=1,
            ),
        ),
    )


class _FakeStream:
    def __init__(self, events):
        self._events = events

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    def __aiter__(self):
        return self._iterate()

    async def _iterate(self):
        for event in self._events:
            yield event

    async def get_final_message(self):
        return SimpleNamespace(
            stop_reason="end_turn",
            usage=SimpleNamespace(input_tokens=123, output_tokens=45),
        )


class FakeLLM:
    """Stands in for anthropic.AsyncAnthropic and records each request."""

    def __init__(self):
        self.requests: list[dict] = []
        self.events = [
            text_event(0, "According to the handbook, "),
            citation_event(1, 0, "cited sentence."),
            text_event(1, "the answer is here."),
            # A citation index outside the retrieved set must be dropped.
            citation_event(1, 99, "bogus"),
        ]
        self.messages = SimpleNamespace(stream=self._stream)

    def _stream(self, **kwargs):
        self.requests.append(kwargs)
        return _FakeStream(self.events)


def make_settings(**overrides) -> Settings:
    values = {
        "anthropic_api_key": "",
        "embedding_provider": "hash",
        "qdrant_path": ":memory:",
        "static_dir": "/nonexistent",
        "top_k": 3,
    }
    return Settings(_env_file=None, **{**values, **overrides})


def make_app(llm=None, **overrides):
    settings = make_settings(**overrides)
    embedder = HashEmbedder()
    store = VectorStore(QdrantClient(":memory:"), settings.collection, embedder.dim)
    return create_app(settings=settings, embedder=embedder, store=store, llm=llm)


@pytest.fixture
def llm() -> FakeLLM:
    return FakeLLM()


@pytest.fixture
def client(llm) -> TestClient:
    return TestClient(make_app(llm=llm))


@pytest.fixture
def sample_pdf() -> bytes:
    return SAMPLE_PDF.read_bytes()


ALICE = {"X-Session-Id": "alice-session-0001"}
BOB = {"X-Session-Id": "bob-session-00002"}
