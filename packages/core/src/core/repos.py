from __future__ import annotations

import threading
from typing import TYPE_CHECKING, final

if TYPE_CHECKING:
    from core.schemas import Chunk, Document, Library


@final
class RWLock:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._readers = 0
        self._read_ready = threading.Condition(self._lock)

    def acquire_read(self) -> None:
        with self._lock:
            self._readers += 1

    def release_read(self) -> None:
        with self._lock:
            self._readers -= 1
            if self._readers == 0:
                self._read_ready.notify_all()

    def acquire_write(self) -> None:
        if not self._lock.acquire(blocking=True):
            raise RuntimeError("Unable to acquire write lock")
        while self._readers > 0:
            _ = self._read_ready.wait()

    def release_write(self) -> None:
        self._lock.release()


@final
class InMemoryLibraryRepo:
    def __init__(self) -> None:
        self._libs: dict[str, Library] = {}
        self._locks: dict[str, RWLock] = {}

    @staticmethod
    def _increment_revision(library: Library) -> None:
        library.revision += 1

    def _get_lock(self, lib_id: str) -> RWLock:
        lock = self._locks.get(lib_id)
        if lock is None:
            lock = RWLock()
            self._locks[lib_id] = lock
        return lock

    def create(self, library: Library) -> None:
        lock = self._get_lock(library.id)
        lock.acquire_write()
        try:
            self._libs[library.id] = library
            library.revision = max(library.revision, 0)
        finally:
            lock.release_write()

    def get(self, library_id: str) -> Library | None:
        lock = self._get_lock(library_id)
        lock.acquire_read()
        try:
            return self._libs.get(library_id)
        finally:
            lock.release_read()

    def update(self, library: Library) -> None:
        lock = self._get_lock(library.id)
        lock.acquire_write()
        try:
            if library.id not in self._libs:
                raise ValueError("Library not found")
            self._libs[library.id] = library
        finally:
            lock.release_write()

    def delete(self, library_id: str) -> None:
        lock = self._get_lock(library_id)
        lock.acquire_write()
        try:
            _ = self._libs.pop(library_id, None)
        finally:
            lock.release_write()

    def list_libraries(self) -> list[Library]:
        return list(self._libs.values())

    def create_document(self, lib_id: str, doc: Document) -> None:
        lock = self._get_lock(lib_id)
        lock.acquire_write()
        try:
            library = self._libs.get(lib_id)
            if library is None:
                raise ValueError("Library not found")
            if any(existing.id == doc.id for existing in library.documents):
                raise ValueError("Document already exists")
            library.documents.append(doc)
            self._increment_revision(library)
        finally:
            lock.release_write()

    def get_document(self, lib_id: str, doc_id: str) -> Document | None:
        lock = self._get_lock(lib_id)
        lock.acquire_read()
        try:
            library = self._libs.get(lib_id)
            if library is None:
                return None
            return next((doc for doc in library.documents if doc.id == doc_id), None)
        finally:
            lock.release_read()

    def update_document(self, lib_id: str, doc_id: str, updated_doc: Document) -> None:
        lock = self._get_lock(lib_id)
        lock.acquire_write()
        try:
            library = self._libs.get(lib_id)
            if library is None:
                raise ValueError("Library not found")
            for index, doc in enumerate(library.documents):
                if doc.id == doc_id:
                    library.documents[index] = updated_doc
                    self._increment_revision(library)
                    return
            raise ValueError("Document not found")
        finally:
            lock.release_write()

    def delete_document(self, lib_id: str, doc_id: str) -> None:
        lock = self._get_lock(lib_id)
        lock.acquire_write()
        try:
            library = self._libs.get(lib_id)
            if library is not None:
                original_count = len(library.documents)
                library.documents = [
                    doc for doc in library.documents if doc.id != doc_id
                ]
                if len(library.documents) != original_count:
                    self._increment_revision(library)
        finally:
            lock.release_write()

    def create_chunk(self, lib_id: str, doc_id: str, chunk: Chunk) -> None:
        lock = self._get_lock(lib_id)
        lock.acquire_write()
        try:
            library = self._libs.get(lib_id)
            if library is None:
                raise ValueError("Library not found")
            document = next(
                (doc for doc in library.documents if doc.id == doc_id), None
            )
            if document is None:
                raise ValueError("Document not found")
            if any(existing.id == chunk.id for existing in document.chunks):
                raise ValueError("Chunk already exists")
            document.chunks.append(chunk)
            self._increment_revision(library)
        finally:
            lock.release_write()

    def get_chunk(self, lib_id: str, doc_id: str, chunk_id: str) -> Chunk | None:
        lock = self._get_lock(lib_id)
        lock.acquire_read()
        try:
            document = self.get_document(lib_id, doc_id)
            if document is None:
                return None
            return next((ck for ck in document.chunks if ck.id == chunk_id), None)
        finally:
            lock.release_read()

    def update_chunk(
        self, lib_id: str, doc_id: str, chunk_id: str, updated_chunk: Chunk
    ) -> None:
        lock = self._get_lock(lib_id)
        lock.acquire_write()
        try:
            library = self._libs.get(lib_id)
            if library is None:
                raise ValueError("Library not found")
            document = next(
                (doc for doc in library.documents if doc.id == doc_id), None
            )
            if document is None:
                raise ValueError("Document not found")
            for index, chunk in enumerate(document.chunks):
                if chunk.id == chunk_id:
                    document.chunks[index] = updated_chunk
                    self._increment_revision(library)
                    return
            raise ValueError("Chunk not found")
        finally:
            lock.release_write()

    def delete_chunk(self, lib_id: str, doc_id: str, chunk_id: str) -> None:
        lock = self._get_lock(lib_id)
        lock.acquire_write()
        try:
            library = self._libs.get(lib_id)
            if library is None:
                return
            document = next(
                (doc for doc in library.documents if doc.id == doc_id), None
            )
            if document is not None:
                original_count = len(document.chunks)
                document.chunks = [
                    chunk for chunk in document.chunks if chunk.id != chunk_id
                ]
                if len(document.chunks) != original_count:
                    self._increment_revision(library)
        finally:
            lock.release_write()
