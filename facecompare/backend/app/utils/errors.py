"""Typed application errors and their HTTP mapping.

Every failure that reaches the FastAPI exception handlers is an
:class:`AppError`, so clients always receive the same structured shape::

    {"success": false, "error": {"code": "...", "message": "...", "details": {}}}

Messages never contain image bytes or pixel data (privacy rule).
"""

from __future__ import annotations

from typing import Any


class ErrorCode:
    """Stable machine-readable error codes."""

    BAD_REQUEST = "BAD_REQUEST"
    EMPTY_UPLOAD = "EMPTY_UPLOAD"
    PAYLOAD_TOO_LARGE = "PAYLOAD_TOO_LARGE"
    UNSUPPORTED_FORMAT = "UNSUPPORTED_FORMAT"
    CORRUPT_IMAGE = "CORRUPT_IMAGE"
    IMAGE_TOO_LARGE = "IMAGE_TOO_LARGE"
    IMAGE_TOO_MANY_PIXELS = "IMAGE_TOO_MANY_PIXELS"
    IMAGE_MEMORY_LIMIT = "IMAGE_MEMORY_LIMIT"
    MISSING_FILE = "MISSING_FILE"
    INVALID_FIELD = "INVALID_FIELD"
    FACE_NOT_FOUND = "FACE_NOT_FOUND"
    MULTIPLE_FACES = "MULTIPLE_FACES"
    INCONCLUSIVE = "INCONCLUSIVE"
    TIMEOUT = "TIMEOUT"
    CONCURRENCY_LIMIT = "CONCURRENCY_LIMIT"
    SERVICE_UNAVAILABLE = "SERVICE_UNAVAILABLE"
    NOT_FOUND = "NOT_FOUND"
    INTERNAL_ERROR = "INTERNAL_ERROR"


#: Error code → HTTP status, used when an error is reported as structured data
#: (e.g. inside a validation report) rather than raised through the handler.
STATUS_BY_CODE: dict[str, int] = {
    ErrorCode.BAD_REQUEST: 400,
    ErrorCode.EMPTY_UPLOAD: 400,
    ErrorCode.MISSING_FILE: 400,
    ErrorCode.INVALID_FIELD: 422,
    ErrorCode.PAYLOAD_TOO_LARGE: 413,
    ErrorCode.UNSUPPORTED_FORMAT: 415,
    ErrorCode.CORRUPT_IMAGE: 422,
    ErrorCode.IMAGE_TOO_LARGE: 422,
    ErrorCode.IMAGE_TOO_MANY_PIXELS: 422,
    ErrorCode.IMAGE_MEMORY_LIMIT: 422,
    ErrorCode.FACE_NOT_FOUND: 422,
    ErrorCode.MULTIPLE_FACES: 422,
    ErrorCode.INCONCLUSIVE: 200,
    ErrorCode.TIMEOUT: 504,
    ErrorCode.CONCURRENCY_LIMIT: 503,
    ErrorCode.SERVICE_UNAVAILABLE: 503,
    ErrorCode.NOT_FOUND: 404,
    ErrorCode.INTERNAL_ERROR: 500,
}


def http_status_for_code(code: str, default: int = 422) -> int:
    """Resolve the HTTP status for a stable error code."""
    return STATUS_BY_CODE.get(code, default)


class AppError(Exception):
    """Base class for all expected, user-facing failures."""

    code: str = ErrorCode.BAD_REQUEST
    http_status: int = 400

    def __init__(
        self,
        message: str,
        *,
        code: str | None = None,
        http_status: int | None = None,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        if code is not None:
            self.code = code
        if http_status is not None:
            self.http_status = http_status
        self.details: dict[str, Any] = details or {}

    def to_dict(self) -> dict[str, Any]:
        """Structured payload for the HTTP response."""
        payload: dict[str, Any] = {"code": self.code, "message": self.message}
        if self.details:
            payload["details"] = self.details
        return payload


class BadRequestError(AppError):
    code = ErrorCode.BAD_REQUEST
    http_status = 400


class MissingFileError(AppError):
    code = ErrorCode.MISSING_FILE
    http_status = 400


class EmptyUploadError(AppError):
    code = ErrorCode.EMPTY_UPLOAD
    http_status = 400


class PayloadTooLargeError(AppError):
    code = ErrorCode.PAYLOAD_TOO_LARGE
    http_status = 413


class UnsupportedFormatError(AppError):
    code = ErrorCode.UNSUPPORTED_FORMAT
    http_status = 415


class CorruptImageError(AppError):
    code = ErrorCode.CORRUPT_IMAGE
    http_status = 422


class ImageDimensionError(AppError):
    """Image is too large in pixels or would need too much decoded memory."""

    code = ErrorCode.IMAGE_TOO_LARGE
    http_status = 422


class InvalidImageError(AppError):
    code = ErrorCode.INVALID_FIELD
    http_status = 422


class FaceNotFoundError(AppError):
    """No face could be detected — the caller must supply a clearer image."""

    code = ErrorCode.FACE_NOT_FOUND
    http_status = 422


class MultipleFacesError(AppError):
    """More than one face: the detector refuses to choose one silently."""

    code = ErrorCode.MULTIPLE_FACES
    http_status = 422


class NotFoundError(AppError):
    code = ErrorCode.NOT_FOUND
    http_status = 404


class TimeoutError_(AppError):
    code = ErrorCode.TIMEOUT
    http_status = 504


class ServiceUnavailableError(AppError):
    code = ErrorCode.SERVICE_UNAVAILABLE
    http_status = 503


class InternalError(AppError):
    code = ErrorCode.INTERNAL_ERROR
    http_status = 500
