from __future__ import annotations

from typing import cast

from api.main import app
from core.domain.value_objects import IndexType
from fastapi.testclient import TestClient

client = TestClient(app)


def test_create_library() -> None:
    response = client.post(
        "/api/v1/libraries/", json={"id": "test_lib", "name": "Test Library"}
    )
    assert response.status_code == 201
    data = cast(dict[str, object], response.json())
    assert data["id"] == "test_lib"
    assert data["name"] == "Test Library"


def test_create_document() -> None:
    _ = client.post("/api/v1/libraries/", json={"id": "lib1", "name": "Lib1"})
    response = client.post(
        "/api/v1/libraries/lib1/documents/", json={"id": "doc1", "title": "Doc1"}
    )
    assert response.status_code == 201
    data = cast(dict[str, object], response.json())
    assert data["id"] == "doc1"


def test_create_chunk() -> None:
    _ = client.post("/api/v1/libraries/", json={"id": "lib2", "name": "Lib2"})
    _ = client.post("/api/v1/libraries/lib2/documents/", json={"id": "doc2"})
    response = client.post(
        "/api/v1/libraries/lib2/documents/doc2/chunks/",
        json={"id": "ch1", "text": "text", "embedding": [1.0, 0.0]},
    )
    assert response.status_code == 201
    data = cast(dict[str, object], response.json())
    assert data["id"] == "ch1"
    assert data["text"] == "text"


def test_update_chunk_success() -> None:
    _ = client.post(
        "/api/v1/libraries/", json={"id": "lib_update", "name": "Lib Update"}
    )
    _ = client.post(
        "/api/v1/libraries/lib_update/documents/", json={"id": "doc_update"}
    )
    _ = client.post(
        "/api/v1/libraries/lib_update/documents/doc_update/chunks/",
        json={"id": "ch_update", "text": "original text", "embedding": [1.0, 0.0]},
    )
    response = client.patch(
        "/api/v1/libraries/lib_update/documents/doc_update/chunks/ch_update",
        json={"text": "updated text"},
    )
    assert response.status_code == 200
    data = cast(dict[str, object], response.json())
    assert data["text"] == "updated text"
    assert data["id"] == "ch_update"


def test_update_chunk_empty_body() -> None:
    _ = client.post("/api/v1/libraries/", json={"id": "lib_empty", "name": "Lib Empty"})
    _ = client.post("/api/v1/libraries/lib_empty/documents/", json={"id": "doc_empty"})
    _ = client.post(
        "/api/v1/libraries/lib_empty/documents/doc_empty/chunks/",
        json={"id": "ch_empty", "text": "text", "embedding": [1.0, 0.0]},
    )
    response = client.patch(
        "/api/v1/libraries/lib_empty/documents/doc_empty/chunks/ch_empty",
        json={},
    )
    assert response.status_code == 422  # Validation error


def test_update_chunk_extra_field() -> None:
    _ = client.post("/api/v1/libraries/", json={"id": "lib_extra", "name": "Lib Extra"})
    _ = client.post("/api/v1/libraries/lib_extra/documents/", json={"id": "doc_extra"})
    _ = client.post(
        "/api/v1/libraries/lib_extra/documents/doc_extra/chunks/",
        json={"id": "ch_extra", "text": "text", "embedding": [1.0, 0.0]},
    )
    response = client.patch(
        "/api/v1/libraries/lib_extra/documents/doc_extra/chunks/ch_extra",
        json={"invalid_field": "value"},
    )
    assert response.status_code == 422  # Validation error


def test_update_chunk_empty_text() -> None:
    _ = client.post("/api/v1/libraries/", json={"id": "lib_text", "name": "Lib Text"})
    _ = client.post("/api/v1/libraries/lib_text/documents/", json={"id": "doc_text"})
    _ = client.post(
        "/api/v1/libraries/lib_text/documents/doc_text/chunks/",
        json={"id": "ch_text", "text": "text", "embedding": [1.0, 0.0]},
    )
    response = client.patch(
        "/api/v1/libraries/lib_text/documents/doc_text/chunks/ch_text",
        json={"text": ""},
    )
    assert response.status_code == 422  # Validation error


def test_index_library() -> None:
    _ = client.post("/api/v1/libraries/", json={"id": "lib3", "name": "Lib3"})
    _ = client.post("/api/v1/libraries/lib3/documents/", json={"id": "doc3"})
    _ = client.post(
        "/api/v1/libraries/lib3/documents/doc3/chunks/",
        json={"id": "ch2", "text": "text2", "embedding": [0.5, 0.5]},
    )
    response = client.post(
        "/api/v1/libraries/lib3/index", json={"index_type": IndexType.BRUTEFORCE.value}
    )
    assert response.status_code == 200
    payload = cast(dict[str, str], response.json())
    assert "Index built" in payload["message"]


def test_search() -> None:
    _ = client.post("/api/v1/libraries/", json={"id": "search_lib", "name": "Search"})
    _ = client.post(
        "/api/v1/libraries/search_lib/documents/",
        json={"id": "search_doc", "title": "Doc"},
    )
    _ = client.post(
        "/api/v1/libraries/search_lib/documents/search_doc/chunks/",
        json={
            "id": "search_chunk",
            "text": "Vector content",
            "embedding": [1.0, 0.0],
            "metadata": {"topic": "science"},
        },
    )
    index_response = client.post(
        "/api/v1/libraries/search_lib/index",
        json={"index_type": IndexType.BRUTEFORCE.value},
    )
    assert index_response.status_code == 200
    response = client.post(
        "/api/v1/libraries/search_lib/search",
        json={"embedding": [1.0, 0.0], "k": 1},
    )
    assert response.status_code == 200
    data = cast(dict[str, object], response.json())
    results = cast(list[dict[str, object]], data["results"])
    assert results
    top_result = results[0]
    assert top_result["chunk_id"] == "search_chunk"
    assert top_result["document_id"] == "search_doc"
