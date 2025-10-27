from __future__ import annotations

import json
from dataclasses import dataclass
from math import sqrt
from pathlib import Path
from typing import TYPE_CHECKING

from core.domain.value_objects import (
    ID,
    Embedding,
    IndexType,
    IndexVectorID,
    make_index_vector_id,
)
from core.index_registry import (
    IndexState,
    InMemoryIndexRegistry,
    VectorRecord,
)
from core.indexes import BruteForceIndex, IVFFlatIndex, IVFPQIndex
from core.result import Err, Ok, Result

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    from core.domain.entities import Index
    from core.repos import InMemoryLibraryRepo
    from core.schemas import Library, Metadata


class LibraryNotFoundError(Exception):
    def __init__(self, library_id: ID) -> None:
        super().__init__(f"Library '{library_id}' was not found")
        self.library_id: ID = library_id


class IndexBuildError(Exception):
    pass


class QueryError(Exception):
    pass


IndexingError = LibraryNotFoundError | IndexBuildError


def _err(error: IndexingError) -> Err[IndexingError]:
    return Err(error)


@dataclass(slots=True)
class IndexBuildOptions:
    index_type: IndexType | None = None
    n_lists: int | None = None
    n_probes: int | None = None
    num_subvectors: int | None = None
    num_codewords: int | None = None


@dataclass(frozen=True, slots=True)
class SearchMatch:
    vector_id: IndexVectorID
    document_id: ID
    chunk_id: ID
    distance: float
    metadata: Metadata | None
    document_metadata: Metadata | None


def _metric_distance(metric: str, a: Sequence[float], b: Sequence[float]) -> float:
    if metric == "l2":
        return sqrt(sum((x - y) ** 2 for x, y in zip(a, b, strict=False)))
    dot = sum(x * y for x, y in zip(a, b, strict=False))
    norm_a = sqrt(sum(x * x for x in a))
    norm_b = sqrt(sum(y * y for y in b))
    if norm_a == 0 or norm_b == 0:
        return 1.0
    similarity = dot / (norm_a * norm_b)
    return 1.0 - similarity


def _metadata_matches(record: VectorRecord, filters: Mapping[str, object]) -> bool:
    if not filters:
        return True
    chunk_metadata = record.metadata.model_dump() if record.metadata is not None else {}
    document_metadata = (
        record.document_metadata.model_dump()
        if record.document_metadata is not None
        else {}
    )
    for key, value in filters.items():
        if key == "document_id" and record.document_id == value:
            continue
        if key == "chunk_id" and record.chunk_id == value:
            continue
        if chunk_metadata.get(key) == value:
            continue
        if document_metadata.get(key) == value:
            continue
        return False
    return True


@dataclass(slots=True)
class IndexingService:
    libraries: InMemoryLibraryRepo
    registry: InMemoryIndexRegistry

    def _resolve_index_type(
        self, library_type: IndexType, options: IndexBuildOptions | None
    ) -> IndexType:
        if options is not None and options.index_type is not None:
            return options.index_type
        return library_type

    @staticmethod
    def _merge_options(
        desired_type: IndexType, options: IndexBuildOptions | None
    ) -> IndexBuildOptions:
        if options is None:
            return IndexBuildOptions(index_type=desired_type)
        return IndexBuildOptions(
            index_type=desired_type,
            n_lists=options.n_lists,
            n_probes=options.n_probes,
            num_subvectors=options.num_subvectors,
            num_codewords=options.num_codewords,
        )

    def _storage_folder(self, library_id: ID) -> Path:
        return Path("data") / str(library_id)

    def _persist_state(self, state: IndexState) -> None:
        folder = self._storage_folder(state.library_id)
        _ = folder.mkdir(parents=True, exist_ok=True)
        state.index.save(str(folder))
        self._write_metadata(folder, state.vectors)

    @staticmethod
    def _write_metadata(
        folder: Path, vectors: dict[IndexVectorID, VectorRecord]
    ) -> None:
        metadata: dict[str, dict[str, object | None]] = {}
        inverted: dict[str, dict[str, list[str]]] = {}
        for vector_id, record in vectors.items():
            str_id = str(vector_id)
            chunk_dump: dict[str, object] | None = (
                record.metadata.model_dump() if record.metadata else None
            )
            document_dump: dict[str, object] | None = (
                record.document_metadata.model_dump()
                if record.document_metadata
                else None
            )
            metadata[str_id] = {
                "document_id": str(record.document_id),
                "chunk_id": str(record.chunk_id),
                "metadata": chunk_dump,
                "document_metadata": document_dump,
            }
            doc_bucket = inverted.setdefault("document_id", {})
            doc_bucket.setdefault(str(record.document_id), []).append(str_id)
            chunk_bucket = inverted.setdefault("chunk_id", {})
            chunk_bucket.setdefault(str(record.chunk_id), []).append(str_id)
            if chunk_dump is not None:
                for key, value in chunk_dump.items():
                    field_bucket = inverted.setdefault(f"chunk.{key}", {})
                    field_bucket.setdefault(str(value), []).append(str_id)
            if document_dump is not None:
                for key, value in document_dump.items():
                    field_bucket = inverted.setdefault(f"document.{key}", {})
                    field_bucket.setdefault(str(value), []).append(str_id)
        _ = (folder / "metadata.json").write_text(
            json.dumps(metadata, indent=2), encoding="utf-8"
        )
        _ = (folder / "meta_index.json").write_text(
            json.dumps(inverted, indent=2), encoding="utf-8"
        )

    def _load_index_from_disk(self, library_id: ID, index_type: IndexType) -> Index:
        folder = self._storage_folder(library_id)
        loaders: dict[IndexType, Callable[[str], Index]] = {
            IndexType.BRUTEFORCE: BruteForceIndex.load,
            IndexType.IVF_FLAT: IVFFlatIndex.load,
            IndexType.IVF_PQ: IVFPQIndex.load,
        }
        try:
            loader = loaders[index_type]
        except KeyError as exc:
            raise IndexBuildError(f"Unsupported index type: {index_type}") from exc
        return loader(str(folder))

    def _create_index(
        self, index_type: IndexType, options: IndexBuildOptions | None
    ) -> Index:
        n_lists = options.n_lists if options else None
        n_probes = options.n_probes if options else None
        num_subvectors = options.num_subvectors if options else None
        num_codewords = options.num_codewords if options else None

        factories: dict[IndexType, Callable[[], Index]] = {
            IndexType.BRUTEFORCE: lambda: BruteForceIndex(),
            IndexType.IVF_FLAT: lambda: IVFFlatIndex(
                n_lists=n_lists or 16,
                default_nprobe=n_probes,
            ),
            IndexType.IVF_PQ: lambda: IVFPQIndex(
                n_lists=n_lists or 16,
                m=num_subvectors or 16,
                ksub=num_codewords or 256,
                default_nprobe=n_probes,
            ),
        }
        try:
            return factories[index_type]()
        except KeyError as exc:
            raise IndexBuildError(f"Unsupported index type: {index_type}") from exc

    def _collect_vectors(
        self, library_id: ID
    ) -> Result[
        tuple[
            Library,
            dict[IndexVectorID, VectorRecord],
            list[tuple[IndexVectorID, Embedding]],
        ],
        LibraryNotFoundError,
    ]:
        library = self.libraries.get(library_id)
        if library is None:
            return Err(LibraryNotFoundError(library_id))
        vector_records: dict[IndexVectorID, VectorRecord] = {}
        vectors: list[tuple[IndexVectorID, Embedding]] = []
        for document in library.documents:
            for chunk in document.chunks:
                vector_id = make_index_vector_id(document.id, chunk.id)
                vectors.append((vector_id, chunk.embedding))
                vector_records[vector_id] = VectorRecord(
                    vector_id=vector_id,
                    document_id=document.id,
                    chunk_id=chunk.id,
                    embedding=chunk.embedding,
                    metadata=chunk.metadata,
                    document_metadata=document.metadata,
                )
        return Ok((library, vector_records, vectors))

    def build_index(
        self, library_id: ID, options: IndexBuildOptions | None = None
    ) -> Result[IndexState, IndexingError]:
        collected = self._collect_vectors(library_id)
        if isinstance(collected, Err):
            return _err(collected.error)
        library, vector_records, vectors = collected.value
        desired_type = self._resolve_index_type(library.index_type, options)
        merged_options = self._merge_options(desired_type, options)
        if not vectors:
            return _err(
                IndexBuildError(
                    "Cannot build index for library without embedded chunks."
                )
            )
        try:
            index = self._create_index(desired_type, merged_options)
        except IndexBuildError as exc:
            return _err(exc)
        index.build(vectors)
        state = IndexState(
            library_id=library.id,
            index_type=desired_type,
            revision=library.revision,
            index=index,
            vectors=vector_records,
        )
        self.registry.save(state)
        library.index_type = desired_type
        self._persist_state(state)
        return Ok(state)

    def ensure_index(
        self, library_id: ID, options: IndexBuildOptions | None = None
    ) -> Result[IndexState, IndexingError]:
        library = self.libraries.get(library_id)
        if library is None:
            return _err(LibraryNotFoundError(library_id))
        desired_type = self._resolve_index_type(library.index_type, options)
        state = self.registry.get(library_id)
        if (
            state is not None
            and state.revision == library.revision
            and state.index_type is desired_type
        ):
            return Ok(state)
        merged_options = self._merge_options(desired_type, options)
        folder = self._storage_folder(library_id)
        if folder.exists():
            try:
                index = self._load_index_from_disk(library_id, desired_type)
            except (
                FileNotFoundError,
                IndexBuildError,
                json.JSONDecodeError,
                ValueError,
            ):
                index = None
            if index is not None:
                collected = self._collect_vectors(library_id)
                if isinstance(collected, Err):
                    return _err(collected.error)
                _, vector_records, _ = collected.value
                restored = IndexState(
                    library_id=library.id,
                    index_type=desired_type,
                    revision=library.revision,
                    index=index,
                    vectors=vector_records,
                )
                self.registry.save(restored)
                library.index_type = desired_type
                return Ok(restored)
        return self.build_index(library_id, merged_options)


@dataclass(slots=True)
class QueryService:
    libraries: InMemoryLibraryRepo
    registry: InMemoryIndexRegistry
    indexing: IndexingService

    def _query_index(
        self,
        index: Index,
        embedding: Embedding,
        *,
        k: int,
        metric: str,
        options: IndexBuildOptions | None,
    ) -> list[tuple[IndexVectorID, float]]:
        if isinstance(index, IVFFlatIndex):
            nprobe = options.n_probes if options else None
            return index.query(embedding, k=k, metric=metric, nprobe=nprobe)
        if isinstance(index, IVFPQIndex):
            nprobe = options.n_probes if options else None
            return index.query(embedding, k=k, metric=metric, nprobe=nprobe)
        return index.query(embedding, k=k, metric=metric)

    def search(
        self,
        library_id: ID,
        embedding: Embedding,
        *,
        k: int = 5,
        metric: str = "cosine",
        filters: Mapping[str, object] | None = None,
        options: IndexBuildOptions | None = None,
    ) -> Result[list[SearchMatch], IndexingError]:
        ensured = self.indexing.ensure_index(library_id, options)
        if isinstance(ensured, Err):
            return _err(ensured.error)
        state = ensured.value
        if not state.vectors:
            return Ok([])
        if filters:
            matching_records = [
                record
                for record in state.iter_vectors()
                if _metadata_matches(record, filters)
            ]
            distances = [
                (
                    record,
                    _metric_distance(metric, embedding.value, record.embedding.value),
                )
                for record in matching_records
            ]
            distances.sort(key=lambda item: item[1])
            matches = [
                SearchMatch(
                    vector_id=record.vector_id,
                    document_id=record.document_id,
                    chunk_id=record.chunk_id,
                    distance=distance,
                    metadata=record.metadata,
                    document_metadata=record.document_metadata,
                )
                for record, distance in distances[:k]
            ]
            return Ok(matches)
        results = self._query_index(
            state.index, embedding, k=k, metric=metric, options=options
        )
        matches: list[SearchMatch] = []
        for identifier, distance in results:
            record = state.vectors.get(identifier)
            if record is None:
                continue
            matches.append(
                SearchMatch(
                    vector_id=identifier,
                    document_id=record.document_id,
                    chunk_id=record.chunk_id,
                    distance=distance,
                    metadata=record.metadata,
                    document_metadata=record.document_metadata,
                )
            )
        return Ok(matches[:k])
