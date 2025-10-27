from __future__ import annotations

from typing import Annotated, ClassVar

from core.domain.value_objects import ID, Embedding, IndexType
from pydantic import AfterValidator, BaseModel, ConfigDict, Field


def _validate_not_empty(value: str) -> str:
    stripped = value.strip()
    if not stripped:
        raise ValueError("Value must be non-empty")
    return stripped


type NonEmptyString = Annotated[str, AfterValidator(_validate_not_empty)]


class Metadata(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(extra="allow")


class Chunk(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(arbitrary_types_allowed=True)

    id: ID
    text: NonEmptyString
    embedding: Embedding
    metadata: Metadata | None = None


class Document(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(arbitrary_types_allowed=True)

    id: ID
    title: str | None = None
    chunks: list[Chunk] = Field(default_factory=list)
    metadata: Metadata | None = None


class Library(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(arbitrary_types_allowed=True)

    id: ID
    name: NonEmptyString
    documents: list[Document] = Field(default_factory=list)
    index_type: IndexType = IndexType.BRUTEFORCE
    revision: int = 0
