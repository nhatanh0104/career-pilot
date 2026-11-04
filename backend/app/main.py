from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.documents import router as documents_router
from app.api.fit import router as fit_router
from app.api.generation import router as generation_router
from app.api.health import router as health_router
from app.api.interviews import router as interviews_router
from app.api.jobs import router as jobs_router
from app.api.search import router as search_router
from app.api.weaknesses import router as weaknesses_router
from app.config import get_settings


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(title="CareerPilot API", version="0.1.0")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.allowed_origins,
        # The frontend sends a bearer token, never cookies.
        allow_credentials=False,
        allow_methods=["GET", "POST", "PATCH", "DELETE"],
        allow_headers=["Authorization", "Content-Type"],
    )
    app.include_router(health_router)
    app.include_router(documents_router)
    app.include_router(search_router)
    app.include_router(jobs_router)
    app.include_router(fit_router)
    app.include_router(generation_router)
    app.include_router(interviews_router)
    app.include_router(weaknesses_router)
    return app


app = create_app()
