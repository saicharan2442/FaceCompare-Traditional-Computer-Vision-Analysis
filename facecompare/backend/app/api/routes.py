"""HTTP endpoints.

Phase 1 exposes:

* ``GET  /health``            liveness probe
* ``GET  /api/v1/info``       machine-readable description of the service
* ``POST /api/v1/validate``   validate one uploaded image end to end

``POST /api/v1/compare`` is added in Phase 6 on top of the same validation
path, so a bad upload can never reach the comparison pipeline.
"""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Any

from fastapi import APIRouter, File, Request, UploadFile
from fastapi.responses import JSONResponse

from app import __version__
from app.config import get_settings
from app.core.comparison_engine import PIPELINE_STAGES, compare_images
from app.core.face_detector import FaceDetector
from app.core.image_loader import load_image_bytes
from app.core.image_validator import validate_upload
from app.schemas.request import DEFAULT_WEIGHTS, ComparisonOptions
from app.schemas.response import (
    DetectResponse,
    CompareResponse,
    HealthResponse,
    InfoResponse,
    LimitInfo,
    MethodInfo,
    ValidateResponse,
)
from app.utils.errors import (
    AppError,
    ErrorCode,
    ServiceUnavailableError,
    TimeoutError_,
    http_status_for_code,
)

logger = logging.getLogger("facecompare.api")

router = APIRouter()

# --- concurrency guard ------------------------------------------------------
# CPU-only machine: comparisons run in worker threads, so we cap how many may
# run at once instead of letting the event loop queue unbounded work.
_gate = asyncio.Semaphore(max(1, get_settings().max_concurrency))


async def _run_limited(coro_factory, *, timeout_s: float, label: str):
    """Run ``coro_factory()`` respecting the concurrency gate and a timeout."""
    try:
        await asyncio.wait_for(_gate.acquire(), timeout=min(timeout_s, 10.0))
    except asyncio.TimeoutError as exc:
        raise ServiceUnavailableError(
            "The server is at its concurrency limit; please retry shortly.",
            code=ErrorCode.CONCURRENCY_LIMIT,
            details={"limit": get_settings().max_concurrency},
        ) from exc
    try:
        return await asyncio.wait_for(coro_factory(), timeout=timeout_s)
    except asyncio.TimeoutError as exc:
        raise TimeoutError_(
            f"{label} exceeded the {timeout_s:.0f}s time budget.",
            details={"operation": label, "timeout_s": timeout_s},
        ) from exc
    finally:
        _gate.release()


# --- GET /health ------------------------------------------------------------
@router.get("/health", response_model=HealthResponse, tags=["meta"])
async def health() -> HealthResponse:
    """Liveness probe used by the platform health check."""
    settings = get_settings()
    return HealthResponse(
        status="ok",
        service=settings.app_name,
        version=__version__,
        detection_available=_cascade_available(),
        uptime_s=_started_at() and (time.time() - _started_at()),  # type: ignore[arg-type]
    )


@router.get("/api/v1/health", response_model=HealthResponse, tags=["meta"])
async def health_alias() -> HealthResponse:
    """Alias of ``/health`` under the versioned prefix."""
    return await health()


def _cascade_available() -> bool:
    """True when the OpenCV Haar cascade resources can be located."""
    try:
        import cv2
        import os

        directory = getattr(cv2.data, "haarcascades", "")
        return bool(directory) and os.path.isfile(
            os.path.join(directory, "haarcascade_frontalface_default.xml")
        )
    except Exception:  # pragma: no cover - defensive
        return False


_START_TIME: float | None = None


def mark_started() -> None:
    """Record process start time (called from the app lifespan)."""
    global _START_TIME
    _START_TIME = time.time()


def _started_at() -> float | None:
    return _START_TIME


# --- GET /api/v1/info -------------------------------------------------------
@router.get(
    "/api/v1/info",
    response_model=InfoResponse,
    tags=["meta"],
    summary="Service, limits and pipeline description",
)
async def info() -> InfoResponse:
    settings = get_settings()
    methods = [
        MethodInfo(
            key="geometric",
            name="Geometric shape comparison",
            stage="primary",
            description=(
                "Normalized Euclidean distances over inter-eye, eye-to-nose, "
                "nose-to-mouth, mouth width, face aspect ratio, jaw width and "
                "symmetry measurements."
            ),
        ),
        MethodInfo(
            key="lbp_texture",
            name="Local Binary Pattern texture comparison",
            stage="primary",
            description=(
                "Uniform LBP histograms per spatial region, compared with "
                "chi-square and Hellinger distances."
            ),
        ),
        MethodInfo(
            key="orb_matching",
            name="ORB feature correspondence",
            stage="primary",
            description=(
                "ORB keypoints + BFMatcher(Hamming) with ratio filtering and "
                "RANSAC affine verification."
            ),
        ),
        MethodInfo(
            key="structural_similarity",
            name="Structural similarity (SSIM)",
            stage="supporting",
            description="scikit-image SSIM over the aligned grayscale faces.",
        ),
        MethodInfo(
            key="edge_similarity",
            name="Edge-map similarity",
            stage="supporting",
            description="IoU of Sobel/Canny edge masks plus gradient-magnitude correlation.",
        ),
        MethodInfo(
            key="histogram_similarity",
            name="Histogram similarity",
            stage="supporting",
            description="Bhattacharyya distance between per-channel colour histograms.",
        ),
    ]
    return InfoResponse(
        service=settings.app_name,
        version=__version__,
        description=(
            "Local, CPU-only comparison of two facial images using traditional "
            "computer vision. Visual similarity only; identity is not established."
        ),
        methods=methods,
        limits=LimitInfo(
            max_upload_bytes=settings.max_upload_bytes,
            max_dimension=settings.max_dimension,
            max_pixels=settings.max_pixels,
            max_decoded_mb=settings.max_decoded_mb,
            supported_formats=list(settings.supported_formats),
            accepted_extensions=sorted(settings.extension_to_format),
        ),
        default_options=ComparisonOptions().model_dump(),
        privacy={
            "images_leave_machine": False,
            "persisted_by_default": False,
            "external_ai_apis": False,
            "neural_face_models": False,
            "temp_files_removed": not settings.keep_temp,
        },
        pipeline=PIPELINE_STAGES,
    )


# --- POST /api/v1/validate --------------------------------------------------
@router.post(
    "/api/v1/validate",
    response_model=ValidateResponse,
    tags=["images"],
    summary="Validate a single uploaded image without running a comparison",
)
async def validate_image(
    request: Request,
    image: UploadFile = File(..., description="JPG, JPEG, PNG or WEBP image"),
) -> ValidateResponse | JSONResponse:
    settings = get_settings()
    started = time.perf_counter()

    # Stream into memory with a hard cap so a malicious upload cannot exhaust
    # RAM before the size check runs.
    data = await _read_capped(image, settings.max_upload_bytes)

    report, _loaded = await _run_limited(
        lambda: asyncio.to_thread(
            validate_upload,
            data,
            image.filename,
            field_name="image",
            settings=settings,
            raise_on_error=False,
        ),
        timeout_s=settings.request_timeout_s,
        label="image_validation",
    )

    elapsed_ms = round((time.perf_counter() - started) * 1000, 2)
    logger.info(
        "validate field=image bytes=%d valid=%s duration_ms=%.2f",
        len(data),
        report.valid,
        elapsed_ms,
    )

    if not report.valid:
        error = report.error or {
            "code": ErrorCode.INVALID_FIELD,
            "message": "The image failed validation.",
        }
        return JSONResponse(
            status_code=http_status_for_code(str(error.get("code", "")), 422),
            content={
                "success": False,
                "status": "INVALID",
                "error": error,
                "image": report.to_dict(),
            },
        )

    payload = ValidateResponse.model_validate(
        {
            "success": True,
            "status": "VALID",
            "image": report.to_dict(),
            "performance": {"processing_time_ms": elapsed_ms},
            "warnings": report.warnings,
        }
    )
    return payload


# --- POST /api/v1/detect ----------------------------------------------------
@router.post(
    "/api/v1/detect",
    response_model=DetectResponse,
    tags=["images"],
    summary="Detect the face in one image and report image quality",
)
async def detect_face_endpoint(
    request: Request,
    image: UploadFile = File(..., description="JPG, JPEG, PNG or WEBP image"),
) -> DetectResponse:
    """Phase 2 endpoint: validation → Haar detection → quality analysis.

    Raises ``FACE_NOT_FOUND`` (422) or ``MULTIPLE_FACES`` (422) with the
    rejected boxes in ``error.details`` rather than guessing.
    """
    settings = get_settings()
    started = time.perf_counter()

    data = await _read_capped(image, settings.max_upload_bytes)
    loaded = await _run_limited(
        lambda: asyncio.to_thread(
            load_image_bytes,
            data,
            field_name="image",
            filename=image.filename,
            settings=settings,
        ),
        timeout_s=settings.request_timeout_s,
        label="image_decoding",
    )

    detector = FaceDetector(settings)
    result = await _run_limited(
        lambda: asyncio.to_thread(detector.detect, loaded.array),
        timeout_s=settings.request_timeout_s,
        label="face_detection",
    )

    elapsed_ms = round((time.perf_counter() - started) * 1000, 2)
    logger.info(
        "detect bytes=%d face=%sx%s duration_ms=%.2f passed_quality=%s",
        len(data),
        result.face_width,
        result.face_height,
        elapsed_ms,
        result.passed_quality_checks,
    )

    return DetectResponse(
        success=True,
        status="DETECTED",
        detection=result.to_dict(),
        performance={"processing_time_ms": elapsed_ms},
        warnings=list(result.notes)
        + ([] if result.passed_quality_checks else ["Image quality checks did not pass."]),
    )


@router.post(
    "/api/v1/compare",
    response_model=CompareResponse,
    tags=["comparison"],
    summary="Compare the visual appearance of two uploaded face regions",
)
async def compare_endpoint(
    image1: UploadFile = File(..., description="First JPG, JPEG, PNG or WEBP image"),
    image2: UploadFile = File(..., description="Second JPG, JPEG, PNG or WEBP image"),
) -> CompareResponse:
    settings = get_settings()
    started = time.perf_counter()
    data1 = await _read_capped(image1, settings.max_upload_bytes)
    data2 = await _read_capped(image2, settings.max_upload_bytes)
    payload = await _run_limited(
        lambda: asyncio.to_thread(
            compare_images,
            data1,
            image1.filename or "image1",
            data2,
            image2.filename or "image2",
            settings,
        ),
        timeout_s=settings.request_timeout_s,
        label="image_comparison",
    )
    payload["performance"]["request_time_ms"] = round(
        (time.perf_counter() - started) * 1000, 2
    )
    logger.info(
        "compare bytes1=%d bytes2=%d duration_ms=%.2f",
        len(data1),
        len(data2),
        payload["performance"]["request_time_ms"],
    )
    return CompareResponse.model_validate(payload)


async def _read_capped(upload: UploadFile, limit: int) -> bytes:
    """Read an upload fully while enforcing the byte cap."""
    chunks: list[bytes] = []
    total = 0
    try:
        while True:
            chunk = await upload.read(1024 * 1024)
            if not chunk:
                break
            total += len(chunk)
            if total > limit:
                from app.utils.errors import PayloadTooLargeError

                raise PayloadTooLargeError(
                    f"Upload exceeds the {limit} byte limit.",
                    details={"max_upload_bytes": limit},
                )
            chunks.append(chunk)
        return b"".join(chunks)
    finally:
        await upload.close()


def api_error_response(exc: AppError) -> JSONResponse:
    """Shared error envelope builder."""
    return JSONResponse(
        status_code=exc.http_status,
        content={"success": False, "error": exc.to_dict()},
    )
