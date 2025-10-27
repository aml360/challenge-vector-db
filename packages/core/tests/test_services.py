from __future__ import annotations

import pytest
from core.domain.value_objects import ID, Embedding, IndexType
from core.index_registry import IndexState, InMemoryIndexRegistry
from core.repos import InMemoryLibraryRepo
from core.result import Ok, Result
from core.schemas import Chunk, Document, Library, Metadata
from core.services import (
    IndexBuildOptions,
    IndexingError,
    IndexingService,
    QueryService,
    SearchMatch,
)

ServicesFixture = tuple[
    InMemoryLibraryRepo,
    InMemoryIndexRegistry,
    IndexingService,
    QueryService,
]


@pytest.fixture()
def services() -> ServicesFixture:
    repo = InMemoryLibraryRepo()
    registry = InMemoryIndexRegistry()
    indexing = IndexingService(repo, registry)
    query = QueryService(repo, registry, indexing)
    return repo, registry, indexing, query


def _metadata(**values: object) -> Metadata:
    return Metadata.model_validate(values)


def _make_library() -> Library:
    chunk_science = Chunk(
        id=ID("c1"),
        text="science",
        embedding=Embedding(value=[1.0, 0.0]),
        metadata=_metadata(topic="science"),
    )
    chunk_sports = Chunk(
        id=ID("c2"),
        text="sports",
        embedding=Embedding(value=[0.0, 1.0]),
        metadata=_metadata(topic="sports"),
    )
    document = Document(
        id=ID("d1"),
        title="Article",
        chunks=[chunk_science, chunk_sports],
        metadata=_metadata(section="news"),
    )
    library = Library(
        id=ID("lib"),
        name="Test Library",
        documents=[document],
        index_type=IndexType.BRUTEFORCE,
    )
    return library


def test_indexing_service_builds_and_persists_state(services: ServicesFixture) -> None:
    repo, registry, indexing, _ = services
    library = _make_library()
    repo.create(library)
    result: Result[IndexState, IndexingError] = indexing.build_index(library.id)
    assert isinstance(result, Ok)
    state = result.value
    assert state.index_type is IndexType.BRUTEFORCE
    stored_state = registry.get(library.id)
    assert stored_state is not None
    assert len(stored_state.vectors) == 2
    assert stored_state.revision == library.revision
    assert state is not None
    assert len(state.vectors) == 2
    assert state.revision == library.revision


def test_query_service_filters_chunk_metadata(services: ServicesFixture) -> None:
    repo, _, indexing, query = services
    library = _make_library()
    repo.create(library)
    build_result = indexing.build_index(library.id)
    assert isinstance(build_result, Ok)
    search: Result[list[SearchMatch], IndexingError] = query.search(
        library.id,
        Embedding(value=[1.0, 0.0]),
        k=5,
        filters={"topic": "science"},
    )
    assert isinstance(search, Ok)
    matches: list[SearchMatch] = search.value
    assert len(matches) == 1
    assert matches[0].chunk_id == ID("c1")


def test_query_service_filters_document_metadata(services: ServicesFixture) -> None:
    repo, _, indexing, query = services
    library = _make_library()
    repo.create(library)
    build_result = indexing.build_index(library.id)
    assert isinstance(build_result, Ok)
    search: Result[list[SearchMatch], IndexingError] = query.search(
        library.id,
        Embedding(value=[0.0, 1.0]),
        k=5,
        filters={"section": "news"},
    )
    assert isinstance(search, Ok)
    matches: list[SearchMatch] = search.value
    assert {match.chunk_id for match in matches} == {ID("c1"), ID("c2")}


def test_ensure_index_rebuilds_after_chunk_mutation(services: ServicesFixture) -> None:
    repo, registry, indexing, _ = services
    library = _make_library()
    repo.create(library)
    first_result = indexing.build_index(library.id)
    assert isinstance(first_result, Ok)
    first_state = first_result.value
    assert len(first_state.vectors) == 2
    new_chunk = Chunk(
        id=ID("c3"),
        text="tech",
        embedding=Embedding(value=[0.5, 0.5]),
        metadata=_metadata(topic="tech"),
    )
    repo.create_chunk(library.id, ID("d1"), new_chunk)
    updated_result = indexing.ensure_index(
        library.id, IndexBuildOptions(index_type=IndexType.IVF_FLAT, n_lists=2)
    )
    assert isinstance(updated_result, Ok)
    updated_state = updated_result.value
    assert updated_state.revision == library.revision
    assert len(updated_state.vectors) == 3
    assert updated_state.index_type is IndexType.IVF_FLAT
    registry_state = registry.get(library.id)
    assert registry_state is not None
    assert registry_state.index_type is IndexType.IVF_FLAT


def test_build_index_with_ivf_pq_stores_original_embeddings(
    services: ServicesFixture,
) -> None:
    repo, registry, indexing, _ = services
    library = _make_library()
    repo.create(library)
    result = indexing.build_index(
        library.id,
        IndexBuildOptions(index_type=IndexType.IVF_PQ, n_lists=2, num_subvectors=2),
    )
    assert isinstance(result, Ok)
    state = result.value
    stored = registry.get(library.id)
    assert stored is not None
    sample_vector = next(iter(stored.vectors.values()))
    assert sample_vector.embedding.value
    assert state.index_type is IndexType.IVF_PQ
