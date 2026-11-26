from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.account import router as account_router
from app.api.documents import router as documents_router
from app.api.fit import router as fit_router
from app.api.generation import router as generation_router
from app.api.health import router as health_router
from app.api.interviews import router as interviews_router
from app.api.jobs import router as jobs_router
from app.api.search import router as search_router
from app.api.weaknesses import router as weaknesses_router
from app.bodylimit import BodySizeLimit
from app.config import get_settings
from app.observability import RequestId, configure_logging, init_sentry
from app.ratelimit import new_limiter


def create_app() -> FastAPI:
    settings = get_settings()
    configure_logging(settings)
    init_sentry(settings)
    app = FastAPI(title="CareerPilot API", version="0.9.0")
    app.state.limiter = new_limiter()
    # User ids already in `app_users` (`app/accounts.py`), per app instance.
    app.state.known_users = set()
    # Both added before CORS, so they run inside it: their 413/500 responses still carry the
    # CORS headers (else the browser reports a 500 as a network error).
    app.add_middleware(RequestId)
    app.add_middleware(
        BodySizeLimit,
        json_limit=settings.max_json_body_bytes,
        upload_limit=settings.max_upload_bytes,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.allowed_origins,
        # The frontend sends a bearer token, never cookies.
        allow_credentials=False,
        allow_methods=["GET", "POST", "PATCH", "DELETE"],
        allow_headers=["Authorization", "Content-Type"],
        # Read by the frontend for 429 messages and error reports.
        expose_headers=["Retry-After", "X-Request-ID"],
    )
    app.include_router(health_router)
    app.include_router(account_router)
    app.include_router(documents_router)
    app.include_router(search_router)
    app.include_router(jobs_router)
    app.include_router(fit_router)
    app.include_router(generation_router)
    app.include_router(interviews_router)
    app.include_router(weaknesses_router)
    return app


app = create_app()
