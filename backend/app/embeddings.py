"""Text embedding providers behind one small interface."""

import hashlib
import math
import re
import threading
from typing import Protocol

from .config import Settings


class Embedder(Protocol):
    name: str
    dim: int

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


class FastEmbedEmbedder:
    """Local ONNX embeddings via fastembed. The model loads on first use."""

    # Output sizes of the supported models, so the vector collection can be
    # created before the model itself has been loaded.
    _DIMS = {
        "BAAI/bge-small-en-v1.5": 384,
        "BAAI/bge-base-en-v1.5": 768,
        "sentence-transformers/all-MiniLM-L6-v2": 384,
    }

    # Memory use during inference grows with batch size. The library default
    # of 256 pushed a 512 MB host out of memory on a multi-page upload.
    _BATCH_SIZE = 8

    def __init__(self, model_name: str, cache_dir: str = "") -> None:
        if model_name not in self._DIMS:
            raise ValueError(
                f"Unsupported EMBEDDING_MODEL {model_name!r}. "
                f"Choose one of: {', '.join(self._DIMS)}"
            )
        self.name = f"fastembed:{model_name}"
        self.dim = self._DIMS[model_name]
        self._model_name = model_name
        self._cache_dir = cache_dir or None
        self._model = None
        # One inference at a time. Peak memory then depends on a single small
        # batch, whatever the number of concurrent uploads and questions.
        self._lock = threading.Lock()

    def _load(self):
        if self._model is None:
            from fastembed import TextEmbedding

            self._model = TextEmbedding(
                self._model_name, cache_dir=self._cache_dir, threads=1
            )
        return self._model

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        with self._lock:
            vectors = self._load().embed(texts, batch_size=self._BATCH_SIZE)
            return [v.tolist() for v in vectors]

    def embed_query(self, text: str) -> list[float]:
        with self._lock:
            return next(iter(self._load().query_embed(text))).tolist()


class HashEmbedder:
    """Dependency-free lexical embeddings (feature hashing of word counts).

    It needs no model download, so the test suite and offline development can
    run the full pipeline. Retrieval quality is keyword-level only; use
    fastembed for real semantic search.
    """

    _TOKEN = re.compile(r"[a-z0-9]+")
    _STOPWORDS = frozenset(
        "a an and are as at be by for from how in is it of on or that the this "
        "to was what when where which who with do does did can i you we they".split()
    )

    def __init__(self, dim: int = 256) -> None:
        self.name = f"hash:{dim}"
        self.dim = dim

    def _embed(self, text: str) -> list[float]:
        vector = [0.0] * self.dim
        for token in self._TOKEN.findall(text.lower()):
            if token in self._STOPWORDS:
                continue
            token = token[:-1] if token.endswith("s") and len(token) > 3 else token
            digest = hashlib.blake2b(token.encode(), digest_size=4).digest()
            vector[int.from_bytes(digest, "big") % self.dim] += 1.0
        norm = math.sqrt(sum(v * v for v in vector)) or 1.0
        return [v / norm for v in vector]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


def build_embedder(settings: Settings) -> Embedder:
    provider = settings.embedding_provider.lower()
    if provider == "fastembed":
        return FastEmbedEmbedder(settings.embedding_model, settings.embedding_cache_dir)
    if provider == "hash":
        return HashEmbedder()
    raise ValueError(f"Unknown EMBEDDING_PROVIDER {settings.embedding_provider!r}")
