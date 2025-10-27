from __future__ import annotations

import importlib
import json
from collections.abc import Callable
from typing import (
    TYPE_CHECKING,
    ParamSpec,
    Protocol,
    TypeVar,
    cast,
)

import httpx
import streamlit as st
from core.domain.value_objects import Embedding
from sdk.client import VectorDBClient, VectorDBError
from sdk.types import ChunkCreate, DocumentCreate, SearchRequest

if TYPE_CHECKING:
    from core.schemas import Chunk, Document, Library

DEFAULT_BASE_URL = "http://localhost:8000/api/v1"
DEFAULT_TIMEOUT_SECONDS = 10.0
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

P = ParamSpec("P")
T = TypeVar("T")


class EmbeddingModel(Protocol):
    def encode(
        self,
        text: str,
        *,
        normalize_embeddings: bool = ...,
        convert_to_numpy: bool = ...,
    ) -> list[float]: ...


@st.cache_resource
def _load_encoder() -> EmbeddingModel:
    try:
        module = importlib.import_module("sentence_transformers")
    except ImportError as exc:  # pragma: no cover - import guard
        msg = "sentence-transformers is required for the dashboard embeddings"
        raise RuntimeError(msg) from exc

    encoder_factory = cast(Callable[[str], EmbeddingModel], module.SentenceTransformer)
    return encoder_factory(MODEL_NAME)


def _build_client(base_url: str, timeout: float) -> VectorDBClient:
    return VectorDBClient(base_url=base_url, timeout=timeout)


def _call(
    action: str,
    func: Callable[P, T],
    *args: P.args,
    **kwargs: P.kwargs,
) -> tuple[bool, T | None]:
    try:
        return True, func(*args, **kwargs)
    except (VectorDBError, httpx.HTTPError) as error:
        _ = st.error(f"{action} failed: {error}")
        return False, None


def _embed(text: str, encoder: EmbeddingModel) -> Embedding:
    values = encoder.encode(
        text,
        normalize_embeddings=True,
        convert_to_numpy=False,
    )
    return Embedding(value=[float(component) for component in values])


_ = st.set_page_config(page_title="Vector DB Playground", layout="wide")
_ = st.title("Vector DB Playground")

with st.sidebar:
    base_url = st.text_input("API base URL", value=DEFAULT_BASE_URL)
    timeout = st.number_input(
        "Timeout (seconds)",
        min_value=1.0,
        max_value=60.0,
        value=DEFAULT_TIMEOUT_SECONDS,
    )
    _ = st.caption(f"Embeddings generated with {MODEL_NAME}")

client: VectorDBClient = _build_client(base_url, timeout)
encoder = _load_encoder()

ok_libraries, libraries = _call("Fetch libraries", client.list_libraries)
library_items: list[Library] = (
    libraries if ok_libraries and libraries is not None else []
)
_ = st.subheader("Libraries")
if library_items:
    _ = st.table(  # pyright: ignore[reportUnknownMemberType]
        [
            {
                "id": str(lib.id),
                "name": lib.name,
                "index": lib.index_type.value,
                "documents": len(lib.documents),
                "revision": lib.revision,
            }
            for lib in library_items
        ]
    )
else:
    _ = st.info("No libraries yet.")

with st.form("create_library"):
    _ = st.write("Create library")
    lib_id = st.text_input("Library ID")
    lib_name = st.text_input("Name")
    submitted = st.form_submit_button("Create")
    if submitted:
        if not lib_id.strip() or not lib_name.strip():
            _ = st.warning("Library ID and name are required")
        else:
            ok_create, _ = _call(
                "Create library", client.create_library, lib_id, lib_name
            )
            if ok_create:
                _ = st.success(f"Library {lib_id} created")
                st.rerun()

if not library_items:
    st.stop()

library_ids = [str(lib.id) for lib in library_items]
selected_library = st.selectbox("Select library", options=library_ids)
cols = st.columns(2)
if cols[0].button("Rebuild index"):
    ok_index, _ = _call("Rebuild index", client.index_library, selected_library)
    if ok_index:
        _ = st.success("Index rebuilt")
        st.rerun()
if cols[1].button("Delete library"):
    ok_delete, _ = _call("Delete library", client.delete_library, selected_library)
    if ok_delete:
        _ = st.success("Library deleted")
        st.rerun()

ok_docs, documents = _call("Fetch documents", client.list_documents, selected_library)
document_items: list[Document] = documents if ok_docs and documents is not None else []
_ = st.subheader("Documents")
if document_items:
    _ = st.table(  # pyright: ignore[reportUnknownMemberType]
        [
            {
                "id": str(doc.id),
                "title": doc.title,
                "chunks": len(doc.chunks),
            }
            for doc in document_items
        ]
    )
else:
    _ = st.info("No documents yet.")

with st.form("create_document"):
    _ = st.write("Create document")
    doc_id = st.text_input("Document ID")
    doc_title = st.text_input("Title", value="", placeholder="Optional")
    submitted_doc = st.form_submit_button("Create document")
    if submitted_doc:
        if not doc_id.strip():
            _ = st.warning("Document ID is required")
        else:
            doc = DocumentCreate(id=doc_id, title=doc_title or None)
            ok_doc, _ = _call(
                "Create document", client.create_document, selected_library, doc
            )
            if ok_doc:
                _ = st.success(f"Document {doc_id} created")
                st.rerun()

if not document_items:
    st.stop()

doc_ids = [str(doc.id) for doc in document_items]
selected_document = st.selectbox("Select document", options=doc_ids)
ok_chunks, chunks = _call(
    "Fetch chunks", client.list_chunks, selected_library, selected_document
)
chunk_items: list[Chunk] = chunks if ok_chunks and chunks is not None else []
_ = st.subheader("Chunks")
if chunk_items:
    _ = st.table(  # pyright: ignore[reportUnknownMemberType]
        [
            {
                "id": str(chunk.id),
                "text": chunk.text,
                "metadata": json.dumps(chunk.metadata.model_dump())
                if chunk.metadata
                else None,
            }
            for chunk in chunk_items
        ]
    )
else:
    _ = st.info("No chunks yet.")

with st.form("create_chunk"):
    _ = st.write("Create chunk")
    chunk_id = st.text_input("Chunk ID")
    chunk_text = st.text_area("Text")
    submitted_chunk = st.form_submit_button("Create chunk")
    if submitted_chunk:
        if not chunk_id.strip() or not chunk_text.strip():
            _ = st.warning("Chunk ID and text are required")
        else:
            embedding = _embed(chunk_text, encoder)
            chunk = ChunkCreate(id=chunk_id, text=chunk_text, embedding=embedding)
            ok_chunk, _ = _call(
                "Create chunk",
                client.create_chunk,
                selected_library,
                selected_document,
                chunk,
            )
            if ok_chunk:
                _ = st.success(f"Chunk {chunk_id} created")
                st.rerun()

_ = st.subheader("Search")
query = st.text_area("Query text")
k = st.slider("k", min_value=1, max_value=20, value=5)
metric = st.selectbox("Metric", options=["cosine", "euclidean"], index=0)
if st.button("Search"):
    if not query.strip():
        _ = st.warning("Enter some text to search")
    else:
        embedding = _embed(query, encoder)
        request = SearchRequest(embedding=embedding, k=k, metric=metric)
        ok_search, response = _call("Search", client.search, selected_library, request)
        if ok_search and response is not None:
            _ = st.json(response)
