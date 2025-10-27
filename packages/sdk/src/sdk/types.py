from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from core.domain.value_objects import Embedding

if TYPE_CHECKING:
    from collections.abc import Iterable

    from core.schemas import Chunk


@dataclass(slots=True)
class LibraryCreate:
    id: str
    name: str


@dataclass(slots=True)
class DocumentCreate:
    id: str
    title: str | None = None
    chunks: list[Chunk] = field(default_factory=list)
    metadata: dict[str, object] | None = None


@dataclass(slots=True)
class ChunkCreate:
    id: str
    text: str
    embedding: Embedding
    metadata: dict[str, object] | None = None

    @classmethod
    def from_raw(
        cls,
        id: str,
        text: str,
        embedding: Iterable[float],
        metadata: dict[str, object] | None = None,
    ) -> ChunkCreate:
        return cls(
            id=id,
            text=text,
            embedding=Embedding(value=list(embedding)),
            metadata=metadata,
        )


@dataclass(slots=True)
class SearchRequest:
    embedding: Embedding
    k: int = 5
    metric: str = "cosine"

    @classmethod
    def from_raw(
        cls,
        embedding: Iterable[float],
        k: int = 5,
        metric: str = "cosine",
    ) -> SearchRequest:
        return cls(embedding=Embedding(value=list(embedding)), k=k, metric=metric)
