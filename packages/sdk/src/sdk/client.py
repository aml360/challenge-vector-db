from __future__ import annotations

from typing import TYPE_CHECKING, cast, final

import httpx
from core.domain.value_objects import ID, Embedding, IndexType
from core.schemas import Chunk, Document, Library, Metadata
from pydantic import ValidationError

from .types import ChunkCreate, DocumentCreate, SearchRequest

type JsonPrimitive = str | int | float | bool | None
type JsonValue = JsonPrimitive | list["JsonValue"] | dict[str, "JsonValue"]
type JsonObject = dict[str, JsonValue]
type JsonArray = list[JsonValue]


def _to_numeric_list(values: JsonValue) -> list[float]:
    if not isinstance(values, list):
        raise VectorDBError("Embedding payload must be a list of numbers")
    numeric: list[float] = []
    for component in values:
        if isinstance(component, (int, float)):
            numeric.append(float(component))
            continue
        raise VectorDBError("Embedding list must contain only numbers")
    return numeric


if TYPE_CHECKING:
    from collections.abc import Iterable


class VectorDBError(Exception):
    """Base exception for SDK errors."""


@final
class VectorDBClient:
    def __init__(
        self,
        base_url: str,
        timeout: float = 10.0,
        headers: dict[str, str] | None = None,
    ) -> None:
        self._base_url: str = base_url.rstrip("/")
        self._headers: dict[str, str] = (
            headers.copy() if headers else {"Content-Type": "application/json"}
        )
        self._client: httpx.Client = httpx.Client(
            base_url=self._base_url, headers=self._headers, timeout=timeout
        )

    def _request(
        self, method: str, endpoint: str, *, json: object | None = None
    ) -> JsonValue:
        try:
            response = self._client.request(method, endpoint, json=json)
            _ = response.raise_for_status()
            return cast(JsonValue, response.json())
        except httpx.HTTPStatusError as error:
            raise VectorDBError(
                f"API error: {error.response.status_code} - {error.response.text}"
            ) from error
        except ValidationError as error:
            raise VectorDBError(f"Validation error: {error}") from error

    def create_library(self, id: str, name: str) -> Library:
        payload = {"id": id, "name": name}
        data = cast(JsonObject, self._request("POST", "/libraries/", json=payload))
        return self._parse_library(data)

    def get_library(self, library_id: str) -> Library:
        data = cast(JsonObject, self._request("GET", f"/libraries/{library_id}"))
        return self._parse_library(data)

    def update_library(
        self,
        library_id: str,
        name: str | None = None,
        index_type: IndexType | None = None,
    ) -> Library:
        payload: dict[str, object] = {}
        if name is not None:
            payload["name"] = name
        if index_type is not None:
            payload["index_type"] = index_type.value
        if not payload:
            raise ValueError("No updates provided")
        data = cast(
            JsonObject,
            self._request("PATCH", f"/libraries/{library_id}", json=payload),
        )
        return self._parse_library(data)

    def delete_library(self, library_id: str) -> None:
        _ = self._request("DELETE", f"/libraries/{library_id}")

    def list_libraries(self) -> list[Library]:
        data = cast(JsonArray, self._request("GET", "/libraries/"))
        return [self._parse_library(cast(JsonObject, item)) for item in data]

    def create_document(self, lib_id: str, doc: DocumentCreate) -> Document:
        payload = {"id": doc.id, "title": doc.title, "metadata": doc.metadata}
        data = cast(
            JsonObject,
            self._request("POST", f"/libraries/{lib_id}/documents/", json=payload),
        )
        created = self._parse_document(data)
        for chunk in doc.chunks:
            _ = self.create_chunk(
                lib_id,
                doc.id,
                ChunkCreate.from_raw(
                    chunk.id,
                    chunk.text,
                    chunk.embedding.value,
                    chunk.metadata.model_dump() if chunk.metadata else None,
                ),
            )
        return created

    def get_document(self, lib_id: str, doc_id: str) -> Document:
        data = cast(
            JsonObject,
            self._request("GET", f"/libraries/{lib_id}/documents/{doc_id}"),
        )
        return self._parse_document(data)

    def update_document(
        self,
        lib_id: str,
        doc_id: str,
        title: str | None = None,
        metadata: Metadata | None = None,
    ) -> Document:
        payload: dict[str, object] = {}
        if title is not None:
            payload["title"] = title
        if metadata is not None:
            payload["metadata"] = metadata.model_dump()
        if not payload:
            raise ValueError("No updates provided")
        data = cast(
            JsonObject,
            self._request(
                "PATCH", f"/libraries/{lib_id}/documents/{doc_id}", json=payload
            ),
        )
        return self._parse_document(data)

    def delete_document(self, lib_id: str, doc_id: str) -> None:
        _ = self._request("DELETE", f"/libraries/{lib_id}/documents/{doc_id}")

    def list_documents(self, lib_id: str) -> list[Document]:
        data = cast(
            JsonArray,
            self._request("GET", f"/libraries/{lib_id}/documents/"),
        )
        return [self._parse_document(cast(JsonObject, item)) for item in data]

    def create_chunk(self, lib_id: str, doc_id: str, chunk: ChunkCreate) -> Chunk:
        payload = {
            "id": chunk.id,
            "text": chunk.text,
            "embedding": chunk.embedding.value,
            "metadata": chunk.metadata,
        }
        data = cast(
            JsonObject,
            self._request(
                "POST",
                f"/libraries/{lib_id}/documents/{doc_id}/chunks/",
                json=payload,
            ),
        )
        return self._parse_chunk(data)

    def get_chunk(self, lib_id: str, doc_id: str, chunk_id: str) -> Chunk:
        data = cast(
            JsonObject,
            self._request(
                "GET", f"/libraries/{lib_id}/documents/{doc_id}/chunks/{chunk_id}"
            ),
        )
        return self._parse_chunk(data)

    def update_chunk(
        self,
        lib_id: str,
        doc_id: str,
        chunk_id: str,
        text: str | None = None,
        embedding: Iterable[float] | Embedding | None = None,
        metadata: Metadata | None = None,
    ) -> Chunk:
        payload: dict[str, object] = {}
        if text is not None:
            payload["text"] = text
        if embedding is not None:
            payload["embedding"] = (
                embedding.value if isinstance(embedding, Embedding) else list(embedding)
            )
        if metadata is not None:
            payload["metadata"] = metadata.model_dump()
        if not payload:
            raise ValueError("No updates provided")
        data = cast(
            JsonObject,
            self._request(
                "PATCH",
                f"/libraries/{lib_id}/documents/{doc_id}/chunks/{chunk_id}",
                json=payload,
            ),
        )
        return Chunk.model_validate(data)

    def delete_chunk(self, lib_id: str, doc_id: str, chunk_id: str) -> None:
        _ = self._request(
            "DELETE", f"/libraries/{lib_id}/documents/{doc_id}/chunks/{chunk_id}"
        )

    def list_chunks(self, lib_id: str, doc_id: str) -> list[Chunk]:
        data = cast(
            JsonArray,
            self._request("GET", f"/libraries/{lib_id}/documents/{doc_id}/chunks/"),
        )
        return [self._parse_chunk(cast(JsonObject, item)) for item in data]

    def index_library(
        self, lib_id: str, index_type: IndexType = IndexType.BRUTEFORCE
    ) -> dict[str, object]:
        payload = {"index_type": index_type.value}
        return cast(
            dict[str, object],
            self._request("POST", f"/libraries/{lib_id}/index", json=payload),
        )

    def search(self, lib_id: str, request: SearchRequest) -> dict[str, object]:
        payload = {
            "embedding": request.embedding.value,
            "k": request.k,
            "metric": request.metric,
        }
        return cast(
            dict[str, object],
            self._request("POST", f"/libraries/{lib_id}/search", json=payload),
        )

    def close(self) -> None:
        self._client.close()

    # TODO: Revisit this pattern of _parse_XXX functions.
    @staticmethod
    def _parse_metadata(raw: JsonValue | Metadata | None) -> Metadata | None:
        if raw is None or isinstance(raw, Metadata):
            return raw
        return Metadata.model_validate(cast(dict[str, object], raw))

    @staticmethod
    def _parse_embedding(raw: JsonValue | Embedding) -> Embedding:
        if isinstance(raw, Embedding):
            return raw
        if isinstance(raw, dict):
            return Embedding.model_validate(raw)
        if isinstance(raw, list):
            return Embedding(value=_to_numeric_list(raw))
        raise VectorDBError("Unsupported embedding payload")

    @classmethod
    def _parse_chunk(cls, raw: JsonObject) -> Chunk:
        payload: dict[str, object] = dict(raw)
        chunk_id = payload.get("id")
        if not isinstance(chunk_id, ID):
            payload["id"] = ID(str(chunk_id))
        payload["embedding"] = cls._parse_embedding(
            cast(JsonValue | Embedding, payload.get("embedding"))
        )
        payload["metadata"] = cls._parse_metadata(
            cast(JsonValue | Metadata | None, payload.get("metadata"))
        )
        return Chunk.model_validate(payload)

    @classmethod
    def _parse_document(cls, raw: JsonObject) -> Document:
        payload: dict[str, object] = dict(raw)
        doc_id = payload.get("id")
        if not isinstance(doc_id, ID):
            payload["id"] = ID(str(doc_id))
        payload["metadata"] = cls._parse_metadata(
            cast(JsonValue | Metadata | None, payload.get("metadata"))
        )
        raw_chunks = cast(
            list[JsonObject],
            payload.get("chunks") or [],
        )
        payload["chunks"] = [cls._parse_chunk(chunk) for chunk in raw_chunks]
        return Document.model_validate(payload)

    @classmethod
    def _parse_library(cls, raw: JsonObject) -> Library:
        payload: dict[str, object] = dict(raw)
        library_id = payload.get("id")
        if not isinstance(library_id, ID):
            payload["id"] = ID(str(library_id))
        raw_documents = cast(
            list[JsonObject],
            payload.get("documents") or [],
        )
        payload["documents"] = [cls._parse_document(doc) for doc in raw_documents]
        return Library.model_validate(payload)
