"""Embedding providers.

The interface returns L2-normalized float32 vectors so the vector store can use a
plain dot product for cosine similarity. ``HashingEmbeddingProvider`` is a
deterministic, dependency-free embedder used for offline tests and as a default
until a real provider (Gemini Embedding 2 / local sentence-transformers) is wired
up in Phase 2.
"""

from __future__ import annotations

import hashlib
import re
from abc import ABC, abstractmethod

import numpy as np

from email_agent.config import Settings, get_settings

_TOKEN = re.compile(r"[a-z0-9]+")


class EmbeddingProvider(ABC):
    dim: int

    @abstractmethod
    def embed(self, texts: list[str]) -> np.ndarray:
        """Return an (len(texts), dim) float32 array of L2-normalized vectors."""

    def embed_one(self, text: str) -> np.ndarray:
        return self.embed([text])[0]

    def ensure_dim(self) -> int:
        """Return the true output dimension, probing the backend if necessary.

        Call before building a vector store: some providers (Gemini) only reveal
        their dimensionality on the first real call.
        """
        return self.dim


def _normalize(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (matrix / norms).astype(np.float32)


class HashingEmbeddingProvider(EmbeddingProvider):
    """Feature-hashing embedder: deterministic across processes (uses md5, not the
    salted built-in ``hash``). Good enough for clustering/search smoke tests."""

    def __init__(self, dim: int = 768):
        self.dim = dim

    def _vector(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        for token in _TOKEN.findall(text.lower()):
            digest = hashlib.md5(token.encode("utf-8")).digest()
            idx = int.from_bytes(digest[:4], "little") % self.dim
            sign = 1.0 if digest[4] & 1 else -1.0
            vec[idx] += sign
        return vec

    def embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        matrix = np.vstack([self._vector(t) for t in texts])
        return _normalize(matrix)


class GeminiEmbeddingProvider(EmbeddingProvider):
    """Gemini Embedding 2 via LangChain. Multimodal-capable and Matryoshka-truncatable;
    we adopt whatever dimensionality the API returns so the vector store stays in sync."""

    def __init__(self, model: str, api_key: str | None, dim: int = 768):
        from langchain_google_genai import GoogleGenerativeAIEmbeddings

        self.dim = dim
        self._probed = False
        self._client = GoogleGenerativeAIEmbeddings(model=model, google_api_key=api_key)

    def ensure_dim(self) -> int:
        if not self._probed:
            self.embed(["dimension probe"])  # updates self.dim from the real output
            self._probed = True
        return self.dim

    def embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        vectors = self._client.embed_documents(list(texts))
        matrix = np.asarray(vectors, dtype=np.float32)
        if matrix.ndim == 2 and matrix.shape[1] != self.dim:
            self.dim = matrix.shape[1]  # trust the model's actual output dimension
        return _normalize(matrix)


def build_embedding_provider(settings: Settings | None = None) -> EmbeddingProvider:
    settings = settings or get_settings()
    provider = settings.embedding_provider.lower()
    if provider == "hashing":
        return HashingEmbeddingProvider(dim=settings.embedding_dim)
    if provider == "gemini":
        return GeminiEmbeddingProvider(
            model=settings.embedding_model,
            api_key=settings.gemini_api_key,
            dim=settings.embedding_dim,
        )
    # 'local' (sentence-transformers) can be added behind this same interface.
    raise ValueError(f"Embedding provider {provider!r} is not implemented.")
