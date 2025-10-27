from __future__ import annotations

from core.index_registry import InMemoryIndexRegistry
from core.repos import InMemoryLibraryRepo
from core.services import IndexingService, QueryService

library_repo = InMemoryLibraryRepo()
index_registry = InMemoryIndexRegistry()
indexing_service = IndexingService(library_repo, index_registry)
query_service = QueryService(library_repo, index_registry, indexing_service)

# Backwards compatible alias for existing routers
repo: InMemoryLibraryRepo = library_repo
