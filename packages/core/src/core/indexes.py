from __future__ import annotations

import json
from abc import ABC, abstractmethod
from pathlib import Path
from typing import TYPE_CHECKING, Literal, Protocol, cast, override

import rindex
from core.domain.entities import Index
from core.domain.value_objects import ID, Embedding, IndexVectorID

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

MetricLiteral = Literal["l2", "cosine"]


class _IvfFlatTrain(Protocol):
    def train(
        self, sample_vectors: Sequence[Sequence[float]], *, max_iters: int = ...
    ) -> None: ...


class _IvfPqTrain(Protocol):
    def train(
        self,
        sample_vectors: Sequence[Sequence[float]],
        *,
        kmeans_iters: int = ...,
        pq_iters: int = ...,
    ) -> None: ...


def _embedding_to_list(embedding: Embedding | Sequence[float]) -> list[float]:
    values: Sequence[float]
    values = embedding.value if isinstance(embedding, Embedding) else embedding
    return [float(component) for component in values]


class RustIndexBase(Index, ABC):
    _metric: MetricLiteral
    _dim: int | None
    _id_to_int: dict[IndexVectorID, int]
    _int_to_id: dict[int, IndexVectorID]
    _next_id: int

    def __init__(self, metric: MetricLiteral = "cosine") -> None:
        self._metric = metric
        self._dim = None
        self._id_to_int = {}
        self._int_to_id = {}
        self._next_id = 0

    def _ensure_dim(self, dim: int) -> None:
        if self._dim is None:
            self._dim = dim
        elif self._dim != dim:
            raise ValueError(
                f"Embedding dimension mismatch: expected {self._dim}, got {dim}"
            )

    def _pack_points(
        self, points: Sequence[tuple[IndexVectorID, Embedding]]
    ) -> tuple[list[int], list[list[float]], int]:
        if not points:
            raise ValueError("points cannot be empty")
        first_embedding = _embedding_to_list(points[0][1])
        dim = len(first_embedding)
        self._ensure_dim(dim)
        ids: list[int] = []
        vectors: list[list[float]] = []
        for identifier, embedding in points:
            values = _embedding_to_list(embedding)
            if len(values) != dim:
                raise ValueError("All embeddings must share the same dimension")
            numeric_id = self._map_id(identifier)
            ids.append(numeric_id)
            vectors.append(values)
        return ids, vectors, dim

    def _map_id(self, identifier: IndexVectorID) -> int:
        try:
            return self._id_to_int[identifier]
        except KeyError:
            numeric = self._next_id
            self._next_id += 1
            self._id_to_int[identifier] = numeric
            self._int_to_id[numeric] = identifier
            return numeric

    def _convert_results(
        self, results: Sequence[tuple[int, float]]
    ) -> list[tuple[IndexVectorID, float]]:
        converted: list[tuple[IndexVectorID, float]] = []
        for numeric_id, distance in results:
            identifier = self._int_to_id.get(numeric_id)
            if identifier is None:
                raise KeyError(f"Unknown vector id {numeric_id}")
            converted.append((identifier, distance))
        return converted

    @staticmethod
    def _mapping_path(folder: Path) -> Path:
        return folder / "id_map.json"

    def _save_mapping(self, folder: Path) -> None:
        mapping: dict[str, str] = {
            str(key): str(value) for key, value in self._int_to_id.items()
        }
        _ = RustIndexBase._mapping_path(folder).write_text(
            json.dumps(mapping, indent=2), encoding="utf-8"
        )

    def _load_mapping(self, folder: Path) -> None:
        path = RustIndexBase._mapping_path(folder)
        mapping_raw = cast(dict[str, str], json.loads(path.read_text(encoding="utf-8")))
        mapping: dict[int, IndexVectorID] = {}
        for key, value in mapping_raw.items():
            idx = ID(value)
            mapping[int(key)] = cast(IndexVectorID, idx)  # pyright: ignore[reportUnnecessaryCast]
        self._int_to_id = mapping
        self._id_to_int = {value: key for key, value in self._int_to_id.items()}
        self._next_id = (max(self._int_to_id.keys()) + 1) if self._int_to_id else 0

    @override
    @abstractmethod
    def save(self, folder: str) -> None: ...

    @classmethod
    @override
    @abstractmethod
    def load(cls, folder: str) -> RustIndexBase: ...


class BruteForceIndex(RustIndexBase):
    _inner: rindex.BruteForceIndex | None
    _dim: int | None

    def __init__(self, metric: MetricLiteral = "cosine") -> None:
        super().__init__(metric)
        self._inner = None

    def _ensure_inner(self, dim: int) -> rindex.BruteForceIndex:
        if self._inner is None:
            self._inner = rindex.BruteForceIndex(dim=dim, metric=self._metric)
            self._dim = dim
        else:
            self._ensure_dim(dim)
        return self._inner

    def _require_inner(self) -> rindex.BruteForceIndex:
        if self._inner is None:
            raise RuntimeError("Index is empty")
        return self._inner

    @override
    def add(self, id: IndexVectorID, embedding: Embedding) -> None:
        self.build([(id, embedding)])

    @override
    def build(
        self, points: list[tuple[IndexVectorID, Embedding]] | None = None
    ) -> None:
        if not points:
            return
        ids, vectors, dim = self._pack_points(points)
        inner = self._ensure_inner(dim)
        inner.add_batch(ids, vectors)

    @override
    def query(
        self, embedding: Embedding, k: int = 5, metric: str = "cosine"
    ) -> list[tuple[IndexVectorID, float]]:
        _ = metric
        inner = self._require_inner()
        vector = _embedding_to_list(embedding)
        if self._dim is not None and len(vector) != self._dim:
            raise ValueError("Query embedding dimension mismatch")
        results = inner.search(vector, k)
        return self._convert_results(results)

    @override
    def save(self, folder: str) -> None:
        inner = self._require_inner()
        path = Path(folder)
        _ = path.mkdir(parents=True, exist_ok=True)
        inner.save(folder)
        self._save_mapping(path)

    @classmethod
    @override
    def load(cls, folder: str) -> BruteForceIndex:
        path = Path(folder)
        manifest_raw = cast(
            dict[str, object],
            json.loads((path / "manifest.json").read_text(encoding="utf-8")),
        )
        metric = cast(MetricLiteral, manifest_raw.get("metric", "cosine"))
        instance = cls(metric=metric)
        inner = rindex.BruteForceIndex.load(folder)
        instance._inner = inner
        instance._dim = inner.dimension()
        if RustIndexBase._mapping_path(path).exists():
            instance._load_mapping(path)
        return instance


class IVFFlatIndex(RustIndexBase):
    _n_lists: int
    _inner: rindex.IVFFlatIndex | None
    _trained: bool
    _default_nprobe: int
    _dim: int | None

    def __init__(
        self,
        n_lists: int = 16,
        n_probes: int | None = None,
        *,
        default_nprobe: int | None = None,
        metric: MetricLiteral = "cosine",
    ) -> None:
        super().__init__(metric)
        self._n_lists = max(1, n_lists)
        self._inner = None
        self._trained = False
        effective = default_nprobe if default_nprobe is not None else n_probes
        self._default_nprobe = effective or min(4, self._n_lists)

    def _ensure_inner(self, dim: int) -> rindex.IVFFlatIndex:
        if self._inner is None:
            self._inner = rindex.IVFFlatIndex(
                dim=dim, nlist=self._n_lists, metric=self._metric
            )
            self._dim = dim
        else:
            self._ensure_dim(dim)
        return self._inner

    def _require_inner(self) -> rindex.IVFFlatIndex:
        if self._inner is None:
            raise RuntimeError("Index is empty")
        return self._inner

    def train(self, samples: Iterable[Embedding], max_iters: int = 20) -> None:
        samples = list(samples)
        if not samples:
            raise ValueError("IVF training requires at least one sample vector")
        vectors = [_embedding_to_list(sample) for sample in samples]
        dim = len(vectors[0])
        inner = self._ensure_inner(dim)
        for vector in vectors:
            if len(vector) != dim:
                raise ValueError("All training vectors must share the same dimension")
        trainer = cast(_IvfFlatTrain, cast(object, inner))
        trainer.train(vectors, max_iters=max_iters)
        self._trained = True

    @override
    def add(self, id: IndexVectorID, embedding: Embedding) -> None:
        self.build([(id, embedding)])

    @override
    def build(
        self, points: list[tuple[IndexVectorID, Embedding]] | None = None
    ) -> None:
        if not points:
            return
        dim = len(_embedding_to_list(points[0][1]))
        inner = self._ensure_inner(dim)
        if not self._trained:
            self.train((embedding for _, embedding in points))
        ids, vectors, _ = self._pack_points(points)
        inner.add_batch(ids, vectors)

    @override
    def query(
        self,
        embedding: Embedding,
        k: int = 5,
        metric: str = "cosine",
        nprobe: int | None = None,
    ) -> list[tuple[IndexVectorID, float]]:
        _ = metric
        inner = self._require_inner()
        vector = _embedding_to_list(embedding)
        if self._dim is not None and len(vector) != self._dim:
            raise ValueError("Query embedding dimension mismatch")
        probe = nprobe or self._default_nprobe
        results = inner.search(vector, k, probe)
        return self._convert_results(results)

    @override
    def save(self, folder: str) -> None:
        inner = self._require_inner()
        path = Path(folder)
        _ = path.mkdir(parents=True, exist_ok=True)
        inner.save(folder)
        self._save_mapping(path)

    @classmethod
    @override
    def load(cls, folder: str) -> IVFFlatIndex:
        path = Path(folder)
        manifest_raw = cast(
            dict[str, object],
            json.loads((path / "manifest.json").read_text(encoding="utf-8")),
        )
        params = cast(dict[str, object], manifest_raw.get("params", {}))
        metric = cast(MetricLiteral, manifest_raw.get("metric", "cosine"))
        nlist_value = int(cast(int | str, params.get("nlist", 16)))
        instance = cls(
            n_lists=nlist_value,
            metric=metric,
        )
        inner = rindex.IVFFlatIndex.load(folder)
        instance._inner = inner
        instance._dim = inner.dimension()
        instance._n_lists = inner.nlist()
        instance._trained = True
        instance._default_nprobe = min(4, instance._n_lists)
        if RustIndexBase._mapping_path(path).exists():
            instance._load_mapping(path)
        return instance


class IVFPQIndex(RustIndexBase):
    _n_lists: int
    _m: int
    _ksub: int
    _inner: rindex.IVFPQIndex | None
    _trained: bool
    _default_nprobe: int
    _default_rerank: int | None
    _dim: int | None

    def __init__(
        self,
        n_lists: int = 16,
        m: int | None = None,
        ksub: int | None = None,
        *,
        n_probes: int | None = None,
        num_subvectors: int | None = None,
        num_codewords: int | None = None,
        default_nprobe: int | None = None,
        default_rerank: int | None = None,
        metric: MetricLiteral = "cosine",
    ) -> None:
        super().__init__(metric)
        self._n_lists = max(1, n_lists)
        effective_m = m if m is not None else (num_subvectors or 16)
        effective_ksub = ksub if ksub is not None else (num_codewords or 256)
        self._m = max(1, effective_m)
        self._ksub = max(1, effective_ksub)
        self._inner = None
        self._trained = False
        effective = default_nprobe if default_nprobe is not None else n_probes
        self._default_nprobe = effective or min(8, self._n_lists)
        self._default_rerank = default_rerank

    def _ensure_inner(self, dim: int) -> rindex.IVFPQIndex:
        if self._inner is None:
            self._inner = rindex.IVFPQIndex(
                dim=dim,
                nlist=self._n_lists,
                m=self._m,
                ksub=self._ksub,
                metric=self._metric,
            )
            self._dim = dim
        else:
            self._ensure_dim(dim)
        return self._inner

    def _require_inner(self) -> rindex.IVFPQIndex:
        if self._inner is None:
            raise RuntimeError("Index is empty")
        return self._inner

    def train(
        self,
        samples: Iterable[Embedding],
        kmeans_iters: int = 20,
        pq_iters: int = 20,
    ) -> None:
        samples = list(samples)
        if not samples:
            raise ValueError("IVFPQ training requires at least one sample vector")
        vectors = [_embedding_to_list(sample) for sample in samples]
        dim = len(vectors[0])
        inner = self._ensure_inner(dim)
        for vector in vectors:
            if len(vector) != dim:
                raise ValueError("All training vectors must share the same dimension")
        trainer = cast(_IvfPqTrain, cast(object, inner))
        trainer.train(
            vectors,
            kmeans_iters=kmeans_iters,
            pq_iters=pq_iters,
        )
        self._trained = True

    @override
    def add(self, id: IndexVectorID, embedding: Embedding) -> None:
        self.build([(id, embedding)])

    @override
    def build(
        self, points: list[tuple[IndexVectorID, Embedding]] | None = None
    ) -> None:
        if not points:
            return
        dim = len(_embedding_to_list(points[0][1]))
        inner = self._ensure_inner(dim)
        if not self._trained:
            self.train((embedding for _, embedding in points))
        ids, vectors, _ = self._pack_points(points)
        inner.add_batch(ids, vectors)

    @override
    def query(
        self,
        embedding: Embedding,
        k: int = 5,
        metric: str = "cosine",
        nprobe: int | None = None,
        rerank_top: int | None = None,
    ) -> list[tuple[IndexVectorID, float]]:
        _ = metric
        inner = self._require_inner()
        vector = _embedding_to_list(embedding)
        if self._dim is not None and len(vector) != self._dim:
            raise ValueError("Query embedding dimension mismatch")
        probe = nprobe or self._default_nprobe
        effective_rerank = (
            rerank_top if rerank_top is not None else self._default_rerank
        )
        results = inner.search(vector, k, probe, effective_rerank)
        return self._convert_results(results)

    @override
    def save(self, folder: str) -> None:
        inner = self._require_inner()
        path = Path(folder)
        _ = path.mkdir(parents=True, exist_ok=True)
        inner.save(folder)
        self._save_mapping(path)

    @classmethod
    @override
    def load(cls, folder: str) -> IVFPQIndex:
        path = Path(folder)
        manifest_raw = cast(
            dict[str, object],
            json.loads((path / "manifest.json").read_text(encoding="utf-8")),
        )
        params = cast(dict[str, object], manifest_raw.get("params", {}))
        metric = cast(MetricLiteral, manifest_raw.get("metric", "cosine"))
        instance = cls(
            n_lists=int(cast(int | str, params.get("nlist", 16))),
            m=int(cast(int | str, params.get("m", 16))),
            ksub=int(cast(int | str, params.get("ksub", 256))),
            metric=metric,
        )
        inner = rindex.IVFPQIndex.load(folder)
        instance._inner = inner
        instance._dim = inner.dimension()
        instance._n_lists = inner.nlist()
        instance._m = inner.m()
        instance._ksub = inner.ksub()
        instance._trained = True
        instance._default_nprobe = min(8, instance._n_lists)
        if RustIndexBase._mapping_path(path).exists():
            instance._load_mapping(path)
        return instance
