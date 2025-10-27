from __future__ import annotations

from dataclasses import dataclass
from unittest.mock import Mock, patch

import httpx
from sdk.client import VectorDBClient
from sdk.types import DocumentCreate, SearchRequest


@dataclass(slots=True)
class StubResponse:
    payload: dict[str, object]

    def json(self) -> dict[str, object]:
        return self.payload

    def raise_for_status(self) -> None:
        return None


def test_client_init() -> None:
    client = VectorDBClient("http://localhost:8000")
    assert isinstance(client, VectorDBClient)
    client.close()


@patch.object(httpx.Client, "request")
def test_create_library(mock_request: Mock) -> None:
    mock_request.return_value = StubResponse({"id": "test", "name": "Test Lib"})

    client = VectorDBClient("http://test")
    library = client.create_library("test", "Test Lib")
    assert library.id == "test"
    assert library.name == "Test Lib"
    mock_request.assert_called_once_with(
        "POST", "/libraries/", json={"id": "test", "name": "Test Lib"}
    )


@patch.object(httpx.Client, "request")
def test_create_document(mock_request: Mock) -> None:
    mock_request.return_value = StubResponse(
        {"id": "doc1", "title": "Doc1", "chunks": [], "metadata": None}
    )

    client = VectorDBClient("http://test")
    document_create = DocumentCreate(id="doc1", title="Doc1")
    document = client.create_document("lib1", document_create)
    assert document.id == "doc1"
    assert mock_request.call_count >= 1


@patch.object(httpx.Client, "request")
def test_search(mock_request: Mock) -> None:
    mock_request.return_value = StubResponse(
        {
            "results": [{"chunk_id": "ch1", "score": 0.1}],
            "chunk_ids": ["ch1"],
        }
    )

    client = VectorDBClient("http://test")
    search_request = SearchRequest.from_raw([1.0, 0.0])
    result = client.search("lib1", search_request)
    assert "results" in result
    mock_request.assert_called_once_with(
        "POST",
        "/libraries/lib1/search",
        json={"embedding": [1.0, 0.0], "k": 5, "metric": "cosine"},
    )
