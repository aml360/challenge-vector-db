from __future__ import annotations

from api.repos import repo
from core.domain.value_objects import ID
from core.schemas import Document, Metadata
from fastapi import APIRouter, HTTPException, status
from pydantic import BaseModel

documents_router = APIRouter(prefix="/libraries/{lib_id}/documents")


class DocumentCreate(BaseModel):
    id: str
    title: str | None = None
    metadata: Metadata | None = None


class DocumentUpdate(BaseModel):
    title: str | None = None
    metadata: Metadata | None = None


@documents_router.post(
    "/", response_model=Document, status_code=status.HTTP_201_CREATED
)
def create_document(lib_id: str, doc_in: DocumentCreate) -> Document:
    library = repo.get(lib_id)
    if library is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Library not found"
        )
    metadata = (
        Metadata.model_validate(doc_in.metadata)
        if doc_in.metadata is not None
        else None
    )
    document = Document(id=ID(doc_in.id), title=doc_in.title, metadata=metadata)
    repo.create_document(lib_id, document)
    return document


@documents_router.get("/{doc_id}", response_model=Document)
def get_document(lib_id: str, doc_id: str) -> Document:
    document = repo.get_document(lib_id, doc_id)
    if document is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Document not found"
        )
    return document


@documents_router.patch("/{doc_id}", response_model=Document)
def update_document(lib_id: str, doc_id: str, doc_update: DocumentUpdate) -> Document:
    document = repo.get_document(lib_id, doc_id)
    if document is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Document not found"
        )
    update_data = doc_update.model_dump(exclude_unset=True)
    updated_document = document.model_copy(update=update_data)
    repo.update_document(lib_id, doc_id, updated_document)
    return updated_document


@documents_router.delete("/{doc_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_document(lib_id: str, doc_id: str) -> None:
    document = repo.get_document(lib_id, doc_id)
    if document is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Document not found"
        )
    repo.delete_document(lib_id, doc_id)


@documents_router.get("/", response_model=list[Document])
def list_documents(lib_id: str) -> list[Document]:
    library = repo.get(lib_id)
    if library is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Library not found"
        )
    return library.documents
