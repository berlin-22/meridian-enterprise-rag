from __future__ import annotations

from collections import defaultdict, deque
from contextlib import asynccontextmanager
import logging
from pathlib import Path
import threading
import time
import uuid
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, RedirectResponse

from meridian_enterprise_rag.api.dependencies import get_answer_generator
from meridian_enterprise_rag.api.routes import router
from meridian_enterprise_rag.core.config import settings
from meridian_enterprise_rag.observability.audit_logger import (
    DEFAULT_AUDIT_LOG_PATH,
    configure_audit_logger,
    emit_audit_event,
)

logger = logging.getLogger("meridian_enterprise_rag.api")


def create_app(
    audit_log_path: Path | None = None,
    warmup: bool | None = None,
) -> FastAPI:
    configure_audit_logger(log_path=audit_log_path or DEFAULT_AUDIT_LOG_PATH)
    should_warmup = (
        audit_log_path is None
        and settings.environment.strip().lower() == "production"
        if warmup is None
        else warmup
    )
    rate_windows: dict[str, deque[float]] = defaultdict(deque)
    rate_lock = threading.Lock()

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        if settings.auto_ingest_on_startup:
            from meridian_enterprise_rag.ingestion.pipeline import ingest_directory
            from meridian_enterprise_rag.retrieval.vector_store import VectorStore

            store = VectorStore()
            if store.count() == 0 and any(settings.source_documents_dir.glob("*.docx")):
                logger.info(
                    "Vector store empty on startup; ingesting from %s",
                    settings.source_documents_dir,
                )
                stored = ingest_directory(settings.source_documents_dir)
                logger.info("Auto-ingestion completed: %d chunks stored.", stored)
        if should_warmup:
            override = application.dependency_overrides.get(get_answer_generator)
            if override is not None:
                override()
            else:
                get_answer_generator()
        yield

    application = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        description="RBAC-enforced Enterprise Hybrid RAG API",
        lifespan=lifespan,
    )

    @application.middleware("http")
    async def request_context_middleware(request: Request, call_next):
        request_id = request.headers.get("X-Request-ID") or str(uuid.uuid4())
        request.state.request_id = request_id
        start = time.perf_counter()

        limit = settings.rate_limit_per_minute
        if settings.environment.strip().lower() == "production" and limit > 0:
            client_ip = request.client.host if request.client else "unknown"
            now = time.monotonic()
            cutoff = now - 60.0
            with rate_lock:
                dq = rate_windows[client_ip]
                while dq and dq[0] <= cutoff:
                    dq.popleft()
                if len(dq) >= limit:
                    emit_audit_event(
                        request_id=request_id,
                        event_type="rate_limited",
                        endpoint=request.url.path,
                        status_code=429,
                        latency_ms=0.0,
                        reason=f"Rate limit exceeded for {client_ip}",
                    )
                    return JSONResponse(
                        status_code=429,
                        content={"detail": "Rate limit exceeded", "request_id": request_id},
                        headers={"X-Request-ID": request_id, "Retry-After": "60"},
                    )
                dq.append(now)

        try:
            response = await call_next(request)
        except Exception as exc:
            elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)
            logger.exception("Unhandled error for request_id=%s: %s", request_id, exc)
            emit_audit_event(
                request_id=request_id,
                event_type="http_error",
                endpoint=request.url.path,
                status_code=500,
                latency_ms=elapsed_ms,
                reason=type(exc).__name__,
            )
            return JSONResponse(
                status_code=500,
                content={
                    "detail": "Internal server error",
                    "request_id": request_id,
                },
                headers={"X-Request-ID": request_id},
            )

        elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)
        response.headers["X-Request-ID"] = request_id
        response.headers["X-Process-Time-Ms"] = str(elapsed_ms)
        return response

    @application.get("/", include_in_schema=False)
    def root_redirect() -> RedirectResponse:
        return RedirectResponse(url="/docs")

    application.include_router(router, prefix="/api/v1")
    return application


app = create_app()


def run() -> None:
    import uvicorn

    uvicorn.run(
        "meridian_enterprise_rag.api.app:app",
        host="0.0.0.0",
        port=8000,
        reload=settings.environment == "development",
    )


if __name__ == "__main__":
    run()