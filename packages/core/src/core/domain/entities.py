from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from core.domain.value_objects import Embedding, IndexVectorID


class Index(ABC):
    @abstractmethod
    def add(self, id: IndexVectorID, embedding: Embedding) -> None: ...

    @abstractmethod
    def build(
        self, points: list[tuple[IndexVectorID, Embedding]] | None = None
    ) -> None: ...

    @abstractmethod
    def query(
        self, embedding: Embedding, k: int = 5, metric: str = "cosine"
    ) -> list[tuple[IndexVectorID, float]]: ...

    @abstractmethod
    def save(self, folder: str) -> None: ...

    @classmethod
    @abstractmethod
    def load(cls, folder: str) -> Index: ...
