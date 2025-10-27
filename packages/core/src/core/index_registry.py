from __future__ import annotations

from dataclasses import dataclass, field
from threading import RLock
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterable

    from core.domain.entities import Index
    from core.domain.value_objects import (
        ID,
        Embedding,
        IndexType,
        IndexVectorID,
    )
    from core.schemas import Metadata


@dataclass(slots=True)
class VectorRecord:
    vector_id: IndexVectorID
    document_id: ID
    chunk_id: ID
    embedding: Embedding
    metadata: Metadata | None = None
    document_metadata: Metadata | None = None


@dataclass(slots=True)
class IndexState:
    library_id: ID
    index_type: IndexType
    revision: int
    index: Index
    vectors: dict[IndexVectorID, VectorRecord] = field(default_factory=dict)

    def iter_vectors(self) -> Iterable[VectorRecord]:
        return self.vectors.values()


class InMemoryIndexRegistry:
    def __init__(self) -> None:
        self._indices: dict[ID, IndexState] = {}
        self._lock: RLock = RLock()

    def get(self, library_id: ID) -> IndexState | None:
        with self._lock:
            return self._indices.get(library_id)

    def save(self, state: IndexState) -> None:
        with self._lock:
            self._indices[state.library_id] = state

    def delete(self, library_id: ID) -> None:
        with self._lock:
            _ = self._indices.pop(library_id, None)

    def clear(self) -> None:
        with self._lock:
            self._indices.clear()
