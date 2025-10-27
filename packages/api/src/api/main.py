from __future__ import annotations

from api.routers.chunks import chunks_router
from api.routers.documents import documents_router
from api.routers.libraries import libraries_router
from api.routers.search import search_router
from fastapi import APIRouter, FastAPI


def create_app() -> FastAPI:
    app = FastAPI(title="Vector DB API")
    api_router = APIRouter(prefix="/api/v1")
    api_router.include_router(libraries_router, tags=["libraries"])
    api_router.include_router(documents_router, tags=["documents"])
    api_router.include_router(chunks_router, tags=["chunks"])
    api_router.include_router(search_router, tags=["search"])
    app.include_router(api_router)
    return app


app = create_app()
