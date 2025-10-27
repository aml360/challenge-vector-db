from core.domain.value_objects import (
    ID,
    Embedding,
    IndexVectorID,
    make_index_vector_id,
)
from core.indexes import BruteForceIndex, IVFFlatIndex, IVFPQIndex


def _vector_id(doc: str, chunk: str) -> IndexVectorID:
    return make_index_vector_id(ID(doc), ID(chunk))


def test_bruteforce_query() -> None:
    index = BruteForceIndex()
    emb_a = Embedding(value=[1.0, 0.0])
    emb_b = Embedding(value=[0.0, 1.0])
    id_a: IndexVectorID = _vector_id("doc", "chunk_a")
    id_b: IndexVectorID = _vector_id("doc", "chunk_b")
    index.add(id_a, emb_a)
    index.add(id_b, emb_b)
    result = index.query(emb_a, k=1, metric="cosine")
    assert result[0][0] == id_a
    assert result[0][1] == 0.0


def test_ivf_flat_query_returns_nearest_neighbor() -> None:
    index = IVFFlatIndex(n_lists=2, n_probes=2)
    points: list[tuple[IndexVectorID, Embedding]] = [
        (_vector_id("d1", "c1"), Embedding(value=[1.0, 0.0])),
        (_vector_id("d1", "c2"), Embedding(value=[0.0, 1.0])),
        (_vector_id("d1", "c3"), Embedding(value=[0.8, 0.2])),
        (_vector_id("d1", "c4"), Embedding(value=[0.2, 0.8])),
    ]
    index.build(points)
    result = index.query(Embedding(value=[0.9, 0.1]), k=1)
    assert result
    assert result[0][0] in {_vector_id("d1", "c1"), _vector_id("d1", "c3")}


def test_ivf_pq_approximate_query() -> None:
    index = IVFPQIndex(n_lists=2, n_probes=2, num_subvectors=2, num_codewords=4)
    points: list[tuple[IndexVectorID, Embedding]] = [
        (_vector_id("d1", "c1"), Embedding(value=[1.0, 0.0])),
        (_vector_id("d1", "c2"), Embedding(value=[0.0, 1.0])),
        (_vector_id("d1", "c3"), Embedding(value=[0.9, 0.1])),
        (_vector_id("d1", "c4"), Embedding(value=[0.1, 0.9])),
    ]
    index.build(points)
    query_embedding = Embedding(value=[0.95, 0.05])
    result = index.query(query_embedding, k=2)
    assert result
    top_ids = {identifier for identifier, _ in result[:2]}
    assert _vector_id("d1", "c1") in top_ids or _vector_id("d1", "c3") in top_ids
