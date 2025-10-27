from __future__ import annotations

from typing import ClassVar

from api.repos import (
    indexing_service,
    library_repo,
    query_service,
)
from core.domain.value_objects import (
    ID,
    Embedding,
    IndexType,
    IndexVectorID,
)
from core.result import Err
from core.schemas import Metadata
from core.services import (
    IndexBuildOptions,
    LibraryNotFoundError,
    SearchMatch,
)
from fastapi import APIRouter, HTTPException, status
from pydantic import BaseModel, ConfigDict, Field

search_router = APIRouter(prefix="/libraries/{lib_id}")


def _to_options(
    *,
    index_type: IndexType | None,
    n_lists: int | None,
    n_probes: int | None,
    num_subvectors: int | None,
    num_codewords: int | None,
) -> IndexBuildOptions | None:
    if (
        index_type is None
        and n_lists is None
        and n_probes is None
        and num_subvectors is None
        and num_codewords is None
    ):
        return None
    return IndexBuildOptions(
        index_type=index_type,
        n_lists=n_lists,
        n_probes=n_probes,
        num_subvectors=num_subvectors,
        num_codewords=num_codewords,
    )


class IndexRequest(BaseModel):
    index_type: IndexType = IndexType.BRUTEFORCE
    n_lists: int | None = Field(default=None, ge=1)
    n_probes: int | None = Field(default=None, ge=1)
    num_subvectors: int | None = Field(default=None, ge=1)
    num_codewords: int | None = Field(default=None, ge=1)


class SearchRequest(BaseModel):
    embedding: list[float]
    k: int = Field(default=5, ge=1)
    metric: str = Field(default="cosine")
    filters: dict[str, object] | None = None
    index_type: IndexType | None = None
    n_lists: int | None = Field(default=None, ge=1)
    n_probes: int | None = Field(default=None, ge=1)
    num_subvectors: int | None = Field(default=None, ge=1)
    num_codewords: int | None = Field(default=None, ge=1)


class SearchResult(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(arbitrary_types_allowed=True)

    vector_id: IndexVectorID
    document_id: ID
    chunk_id: ID
    distance: float
    metadata: Metadata | None = None
    document_metadata: Metadata | None = None


class SearchResponse(BaseModel):
    results: list[SearchResult]


def _as_http_error(error: Exception) -> HTTPException:
    if isinstance(error, LibraryNotFoundError):
        return HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(error),
        )
    return HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(error))


def _coerce_library_id(raw_lib_id: str) -> ID:
    try:
        return ID(raw_lib_id)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)
        ) from exc


def _convert_match(match: SearchMatch) -> SearchResult:
    return SearchResult(
        vector_id=match.vector_id,
        document_id=match.document_id,
        chunk_id=match.chunk_id,
        distance=match.distance,
        metadata=match.metadata,
        document_metadata=match.document_metadata,
    )


@search_router.post("/index", status_code=status.HTTP_200_OK)
def index_library(lib_id: str, req: IndexRequest) -> dict[str, object]:
    library_id = _coerce_library_id(lib_id)
    library = library_repo.get(library_id)
    if library is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Library not found"
        )
    options = IndexBuildOptions(
        index_type=req.index_type,
        n_lists=req.n_lists,
        n_probes=req.n_probes,
        num_subvectors=req.num_subvectors,
        num_codewords=req.num_codewords,
    )
    result = indexing_service.build_index(library_id, options)
    if isinstance(result, Err):
        raise _as_http_error(result.error)
    state = result.value
    return {
        "message": f"Index built with {state.index_type.value}",
        "revision": state.revision,
        "index_type": state.index_type.value,
    }


@search_router.post("/search", response_model=SearchResponse)
def search_library(lib_id: str, req: SearchRequest) -> SearchResponse:
    library_id = _coerce_library_id(lib_id)
    library = library_repo.get(library_id)
    if library is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Library not found"
        )
    options = _to_options(
        index_type=req.index_type,
        n_lists=req.n_lists,
        n_probes=req.n_probes,
        num_subvectors=req.num_subvectors,
        num_codewords=req.num_codewords,
    )
    embedding = Embedding(value=req.embedding)
    result = query_service.search(
        library_id,
        embedding,
        k=req.k,
        metric=req.metric,
        filters=req.filters,
        options=options,
    )
    if isinstance(result, Err):
        raise _as_http_error(result.error)
    matches = [_convert_match(match) for match in result.value]
    return SearchResponse(results=matches)
