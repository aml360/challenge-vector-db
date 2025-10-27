from __future__ import annotations

from typing import ClassVar

from api.repos import repo
from core.domain.value_objects import ID, Embedding
from core.schemas import Chunk, Metadata, NonEmptyString
from fastapi import APIRouter, HTTPException, status
from pydantic import BaseModel, ConfigDict, model_validator

chunks_router = APIRouter(prefix="/libraries/{lib_id}/documents/{doc_id}/chunks")


class ChunkCreate(BaseModel):
    id: str
    text: str
    embedding: list[float]
    metadata: dict[str, object] | None = None


class ChunkUpdate(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid")

    text: NonEmptyString | None = None
    embedding: Embedding | None = None
    metadata: Metadata | None = None

    @model_validator(mode="after")
    def at_least_one_field(self):
        if self.text is None and self.embedding is None and self.metadata is None:
            raise ValueError("At least one field must be provided")
        return self


@chunks_router.post(
    "/",
    response_model=Chunk,
    status_code=status.HTTP_201_CREATED,
)
def create_chunk(lib_id: str, doc_id: str, chunk_in: ChunkCreate) -> Chunk:
    library = repo.get(lib_id)
    if library is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Library not found"
        )
    document = repo.get_document(lib_id, doc_id)
    if document is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Document not found"
        )
    metadata = (
        Metadata.model_validate(chunk_in.metadata)
        if chunk_in.metadata is not None
        else None
    )
    chunk = Chunk(
        id=ID(chunk_in.id),
        text=chunk_in.text,
        embedding=Embedding(value=chunk_in.embedding),
        metadata=metadata,
    )
    try:
        repo.create_chunk(lib_id, doc_id, chunk)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)
        ) from exc
    return chunk


@chunks_router.get("/{chunk_id}", response_model=Chunk)
def get_chunk(lib_id: str, doc_id: str, chunk_id: str) -> Chunk:
    chunk = repo.get_chunk(lib_id, doc_id, chunk_id)
    if chunk is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Chunk not found"
        )
    return chunk


@chunks_router.patch("/{chunk_id}", response_model=Chunk)
def update_chunk(
    lib_id: str, doc_id: str, chunk_id: str, chunk_update: ChunkUpdate
) -> Chunk:
    chunk = repo.get_chunk(lib_id, doc_id, chunk_id)
    if chunk is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Chunk not found"
        )
    update_data: dict[str, object] = {}
    if chunk_update.text is not None:
        update_data["text"] = chunk_update.text
    if chunk_update.embedding is not None:
        update_data["embedding"] = chunk_update.embedding
    if chunk_update.metadata is not None:
        update_data["metadata"] = chunk_update.metadata
    if not update_data:
        return chunk
    updated_chunk = chunk.model_copy(update=update_data)
    repo.update_chunk(lib_id, doc_id, chunk_id, updated_chunk)
    return updated_chunk


@chunks_router.delete(
    "/{chunk_id}",
    status_code=status.HTTP_204_NO_CONTENT,
)
def delete_chunk(lib_id: str, doc_id: str, chunk_id: str) -> None:
    chunk = repo.get_chunk(lib_id, doc_id, chunk_id)
    if chunk is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Chunk not found"
        )
    repo.delete_chunk(lib_id, doc_id, chunk_id)


@chunks_router.get("/", response_model=list[Chunk])
def list_chunks(lib_id: str, doc_id: str) -> list[Chunk]:
    document = repo.get_document(lib_id, doc_id)
    if document is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Document not found"
        )
    return document.chunks
