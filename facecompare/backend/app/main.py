"""FastAPI application factory.

Privacy and safety properties enforced here:

* no image bytes are ever written to the log;
* every error response uses the same structured envelope;
* CORS only allows local origins;
* the app never registers a static file mount for uploads — images are not
  persisted (decision D-006).
"""

from __future__ import annotations

import logging
import time
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app import __version__
from app.api.routes import mark_started, router
from app.config import get_settings
from app.utils.errors import AppError, ErrorCode, InternalError

settings = get_settings()

logging.basicConfig(
    level=getattr(logging, settings.log_level, logging.INFO),
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)
logger = logging.getLogger("facecompare")

#: Local dev origins only — the backend never needs a public CORS surface.
DEFAULT_CORS_ORIGINS = [
    "http://localhost:3000",
    "http://127.0.0.1:3000",
    "http://localhost:5173",
    "http://127.0.0.1:5173",
]


@asynccontextmanager
async def lifespan(_: FastAPI):  # noqa: ANN201
    mark_started()
    logger.info(
        "FaceCompare %s starting (detector=%s, max_upload_bytes=%d, concurrency=%d)",
        __version__,
        settings.detector,
        settings.max_upload_bytes,
        settings.max_concurrency,
    )
    yield
    logger.info("FaceCompare shutting down")


def create_app() -> FastAPI:
    """Build the ASGI application."""
    app = FastAPI(
        title="FaceCompare",
        version=__version__,
        description=(
            "Local traditional computer-vision comparison of two facial images. "
            "No external AI APIs and no neural face-recognition models are used. "
            "Results describe visual similarity only and never establish identity."
        ),
        lifespan=lifespan,
        docs_url="/docs",
        redoc_url="/redoc",
    )

    origins = [
        origin.strip()
        for origin in (
            __import__("os").environ.get("FACECOMPARE_CORS_ORIGINS", "")
            .replace(";", ",")
            .split(",")
            if __import__("os").environ.get("FACECOMPARE_CORS_ORIGINS")
            else DEFAULT_CORS_ORIGINS
        )
        if origin.strip()
    ]
    app.add_middleware(
        CORSMiddleware,
        allow_origins=origins,
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["*"],
        max_age=600,
    )

    @app.exception_handler(AppError)
    async def _app_error(_: Request, exc: AppError) -> JSONResponse:
        logger.warning("app_error code=%s status=%d message=%s", exc.code, exc.http_status, exc.message)
        return JSONResponse(status_code=exc.http_status, content={"success": False, "error": exc.to_dict()})

    @app.exception_handler(RequestValidationError)
    async def _request_validation(_: Request, exc: RequestValidationError) -> JSONResponse:
        # ``exc.errors()`` may contain input values; drop them so no uploaded
        # content can leak into a response or a log line.
        issues: list[dict[str, Any]] = []
        for err in exc.errors():
            issues.append(
                {
                    "field": ".".join(str(p) for p in err.get("loc", [])),
                    "reason": err.get("type", "invalid"),
                }
            )
        return JSONResponse(
            status_code=422,
            content={
                "success": False,
                "error": {
                    "code": ErrorCode.INVALID_FIELD,
                    "message": "The request did not pass validation.",
                    "details": {"issues": issues},
                },
            },
        )

    @app.exception_handler(Exception)
    async def _unhandled(request: Request, exc: Exception) -> JSONResponse:
        # Full traceback goes to the server log only — never to the client.
        logger.exception("unhandled_error path=%s type=%s", request.url.path, type(exc).__name__)
        wrapped = InternalError(
            "An unexpected internal error occurred while processing the request.",
            details={"request_id": request.headers.get("x-request-id", "")},
        )
        return JSONResponse(status_code=500, content={"success": False, "error": wrapped.to_dict()})

    @app.middleware("http")
    async def _timing(request: Request, call_next):  # noqa: ANN001, ANN202
        started = time.perf_counter()
        response = await call_next(request)
        elapsed_ms = round((time.perf_counter() - started) * 1000, 2)
        # Header only: no image metadata in logs or headers.
        response.headers["X-Process-Time-Ms"] = str(elapsed_ms)
        return response

    app.include_router(router)
    return app


app = create_app()


if __name__ == "__main__":  # pragma: no cover
    import uvicorn

    uvicorn.run("app.main:app", host="127.0.0.1", port=8000, reload=True)
