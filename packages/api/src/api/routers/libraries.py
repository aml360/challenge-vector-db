from __future__ import annotations

from api.repos import repo
from core.domain.value_objects import ID, IndexType
from core.schemas import Library
from fastapi import APIRouter, HTTPException, status
from pydantic import BaseModel

libraries_router = APIRouter(prefix="/libraries")


class LibraryCreate(BaseModel):
    id: str
    name: str


class LibraryUpdate(BaseModel):
    name: str | None = None
    index_type: IndexType | None = None


@libraries_router.post("/", response_model=Library, status_code=status.HTTP_201_CREATED)
def create_library(lib_in: LibraryCreate) -> Library:
    library = Library(id=ID(lib_in.id), name=lib_in.name)
    existing = repo.get(library.id)
    if existing is not None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail="Library already exists"
        )
    repo.create(library)
    return library


@libraries_router.get("/{library_id}", response_model=Library)
def get_library(library_id: str) -> Library:
    library = repo.get(library_id)
    if library is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Library not found"
        )
    return library


@libraries_router.patch("/{library_id}", response_model=Library)
def update_library(library_id: str, lib_update: LibraryUpdate) -> Library:
    library = repo.get(library_id)
    if library is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Library not found"
        )
    update_data = lib_update.model_dump(exclude_unset=True)
    if "index_type" in update_data and update_data["index_type"] is not None:
        update_data["index_type"] = IndexType(update_data["index_type"])
    updated_library = library.model_copy(update=update_data)
    repo.update(updated_library)
    return updated_library


@libraries_router.delete("/{library_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_library(library_id: str) -> None:
    library = repo.get(library_id)
    if library is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Library not found"
        )
    repo.delete(library_id)


@libraries_router.get("/", response_model=list[Library])
def list_libraries() -> list[Library]:
    return repo.list_libraries()
