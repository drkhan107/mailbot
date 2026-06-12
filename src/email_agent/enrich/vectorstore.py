"""Vector store interface + a NumPy fallback.

The fallback keeps an in-memory matrix and persists to ``.npz``. It is correct and
fine for tens of thousands of vectors; Phase 2 swaps in TurboVec (TurboQuant 4-bit)
for large local indexes, behind this same interface. Vectors are assumed
L2-normalized, so similarity is a dot product.
"""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np

from email_agent.config import Settings, get_settings


class VectorStore(ABC):
    @abstractmethod
    def add(self, ids: list[str], vectors: np.ndarray) -> None: ...

    @abstractmethod
    def remove(self, ids: list[str]) -> None: ...

    @abstractmethod
    def search(self, query: np.ndarray, k: int = 10) -> list[tuple[str, float]]: ...

    def get(self, id: str) -> np.ndarray | None:
        """Return the stored vector for ``id``, or None. Optional capability."""
        return None

    def mean(self) -> np.ndarray | None:
        """Mean of all stored vectors (the embedding 'cone center'), or None if empty.

        Used to mean-center before clustering: modern embedding models pack every
        vector into a narrow cone, so subtracting the common mean is what makes
        topical structure separable. Optional capability (None = unsupported)."""
        return None

    @abstractmethod
    def __len__(self) -> int: ...

    @abstractmethod
    def save(self) -> None: ...


class NumpyVectorStore(VectorStore):
    def __init__(self, path: str | Path, dim: int):
        self.path = Path(path)
        self.dim = dim
        self._ids: list[str] = []
        self._index: dict[str, int] = {}
        self._matrix = np.zeros((0, dim), dtype=np.float32)
        self._load()

    # --- persistence -------------------------------------------------------
    @property
    def _ids_path(self) -> Path:
        return self.path.with_suffix(".ids.json")

    @property
    def _vec_path(self) -> Path:
        return self.path.with_suffix(".vec.npy")

    def _load(self) -> None:
        if self._ids_path.exists() and self._vec_path.exists():
            self._ids = json.loads(self._ids_path.read_text("utf-8"))
            self._matrix = np.load(self._vec_path)
            self._index = {i: n for n, i in enumerate(self._ids)}

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._ids_path.write_text(json.dumps(self._ids), "utf-8")
        np.save(self._vec_path, self._matrix)

    # --- operations --------------------------------------------------------
    def add(self, ids: list[str], vectors: np.ndarray) -> None:
        if not ids:
            return
        vectors = np.asarray(vectors, dtype=np.float32)
        if vectors.shape[1] != self.dim:
            raise ValueError(f"Expected dim {self.dim}, got {vectors.shape[1]}")
        new_rows: list[np.ndarray] = []
        for i, vec in zip(ids, vectors, strict=True):
            if i in self._index:
                self._matrix[self._index[i]] = vec  # upsert
            else:
                self._index[i] = len(self._ids)
                self._ids.append(i)
                new_rows.append(vec)
        if new_rows:
            self._matrix = np.vstack([self._matrix, np.vstack(new_rows)])

    def remove(self, ids: list[str]) -> None:
        drop = {i for i in ids if i in self._index}
        if not drop:
            return
        keep = [n for n, i in enumerate(self._ids) if i not in drop]
        self._ids = [self._ids[n] for n in keep]
        self._matrix = self._matrix[keep] if keep else np.zeros((0, self.dim), np.float32)
        self._index = {i: n for n, i in enumerate(self._ids)}

    def get(self, id: str) -> np.ndarray | None:
        idx = self._index.get(id)
        return self._matrix[idx].copy() if idx is not None else None

    def mean(self) -> np.ndarray | None:
        if len(self._ids) == 0:
            return None
        return self._matrix.mean(axis=0).astype(np.float32)

    def search(self, query: np.ndarray, k: int = 10) -> list[tuple[str, float]]:
        if len(self._ids) == 0:
            return []
        q = np.asarray(query, dtype=np.float32).reshape(-1)
        scores = self._matrix @ q
        k = min(k, len(self._ids))
        top = np.argpartition(-scores, k - 1)[:k]
        top = top[np.argsort(-scores[top])]
        return [(self._ids[i], float(scores[i])) for i in top]

    def __len__(self) -> int:
        return len(self._ids)


def build_vector_store(
    name: str,
    account_id: int,
    settings: Settings | None = None,
    dim: int | None = None,
) -> VectorStore:
    """Construct a per-account vector store for a named index ('messages'/'topics').

    Each account's index lives in its own folder (``data/vectors/<account_id>/``) so
    semantic search and topic centroids never leak across accounts.
    """
    settings = settings or get_settings()
    dim = dim or settings.embedding_dim
    kind = settings.vector_store.lower()
    if kind == "numpy":
        return NumpyVectorStore(path=settings.account_vector_dir(account_id) / name, dim=dim)
    # 'turbovec' and 'sqlite-vec' are added in Phase 2.
    raise ValueError(
        f"Vector store {kind!r} is not implemented yet; use 'numpy' for now."
    )
