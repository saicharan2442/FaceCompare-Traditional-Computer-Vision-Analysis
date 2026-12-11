"""Image upload validation (Phase 1).

Two layers of validation:

1. **Structural** — field presence, non-empty, byte-size limit, extension
   whitelist, magic-byte signature.  Cheap, no decoding.
2. **Content** — Pillow decode, format cross-check, dimension / pixel / memory
   ceilings, decompression-bomb guard, EXIF orientation.

Every check returns a :class:`ValidationReport` so the API can tell the user
*exactly* what passed and what failed instead of a generic 500.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from app.config import EXTENSION_TO_FORMAT, SUPPORTED_FORMATS, Settings, get_settings
from app.core.image_loader import LoadedImage, load_image_bytes
from app.utils.errors import (
    AppError,
    EmptyUploadError,
    MissingFileError,
    PayloadTooLargeError,
    UnsupportedFormatError,
)
from app.utils.image_utils import sniff_format
from app.utils.security import sanitize_filename


@dataclass
class ValidationReport:
    """Structured result of validating one uploaded image."""

    field_name: str
    filename: str
    valid: bool = False
    byte_size: int = 0
    declared_extension: str = ""
    detected_format: str | None = None
    width: int | None = None
    height: int | None = None
    megapixels: float | None = None
    exif_orientation: int = 1
    exif_orientation_applied: bool = False
    decoded_bytes: int | None = None
    checks: list[dict[str, Any]] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    error: dict[str, Any] | None = None

    def add_check(self, name: str, passed: bool, detail: str) -> None:
        self.checks.append({"check": name, "passed": passed, "detail": detail})

    @property
    def failed_checks(self) -> list[dict[str, Any]]:
        return [c for c in self.checks if not c["passed"]]

    def to_dict(self) -> dict[str, Any]:
        return {
            "field": self.field_name,
            "filename": self.filename,
            "valid": self.valid,
            "byte_size": self.byte_size,
            "declared_extension": self.declared_extension,
            "detected_format": self.detected_format,
            "width": self.width,
            "height": self.height,
            "megapixels": self.megapixels,
            "exif_orientation": self.exif_orientation,
            "exif_orientation_applied": self.exif_orientation_applied,
            "decoded_bytes": self.decoded_bytes,
            "checks": self.checks,
            "warnings": self.warnings,
            "error": self.error,
        }


def check_structural(
    data: bytes | None,
    filename: str | None,
    *,
    field_name: str,
    settings: Settings,
    report: ValidationReport,
) -> None:
    """Cheap checks. Raises :class:`AppError` on the first hard failure."""
    if data is None:
        report.add_check("field_present", False, f"field '{field_name}' missing")
        raise MissingFileError(
            f"Field '{field_name}' is required.",
            details={"field": field_name},
        )
    report.add_check("field_present", True, f"field '{field_name}' received")

    report.byte_size = len(data)
    if len(data) == 0:
        report.add_check("non_empty", False, "0 bytes")
        raise EmptyUploadError(
            f"Field '{field_name}' contains an empty file.",
            details={"field": field_name},
        )
    report.add_check("non_empty", True, f"{len(data)} bytes")

    if len(data) > settings.max_upload_bytes:
        report.add_check("size_limit", False, f"{len(data)} > {settings.max_upload_bytes}")
        raise PayloadTooLargeError(
            f"Upload of {len(data)} bytes exceeds the "
            f"{settings.max_upload_bytes} byte limit.",
            details={
                "field": field_name,
                "byte_size": len(data),
                "max_upload_bytes": settings.max_upload_bytes,
            },
        )
    report.add_check(
        "size_limit",
        True,
        f"{len(data)} / {settings.max_upload_bytes} bytes",
    )

    ext = (filename or "").rsplit(".", 1)[-1].lower() if "." in (filename or "") else ""
    report.declared_extension = ext
    if filename and "." in filename:
        declared = EXTENSION_TO_FORMAT.get(f".{ext}")
        if declared is None:
            report.add_check(
                "extension_whitelist",
                False,
                f".{ext} not in {sorted(EXTENSION_TO_FORMAT)}",
            )
            raise UnsupportedFormatError(
                f"File extension '.{ext}' is not supported. "
                "Supported formats: JPG, JPEG, PNG, WEBP.",
                details={"extension": f".{ext}", "supported": sorted(EXTENSION_TO_FORMAT)},
            )
        report.add_check("extension_whitelist", True, f".{ext} -> {declared}")
    else:
        report.add_check("extension_whitelist", True, "no extension declared; content will decide")

    detected = sniff_format(data)
    report.detected_format = detected
    if detected is None:
        report.add_check("content_signature", False, "no known image signature")
        raise UnsupportedFormatError(
            "The file content is not a recognised image format.",
            details={"reason": "unknown_signature", "declared_extension": ext},
        )
    if detected not in SUPPORTED_FORMATS:
        report.add_check("content_signature", False, f"{detected} not in {list(SUPPORTED_FORMATS)}")
        raise UnsupportedFormatError(
            f"Unsupported image format '{detected}'. Supported formats: JPG, JPEG, PNG, WEBP.",
            details={"detected_format": detected, "supported": list(SUPPORTED_FORMATS)},
        )
    report.add_check("content_signature", True, f"signature -> {detected}")

    if filename and "." in filename:
        declared_fmt = EXTENSION_TO_FORMAT.get(f".{ext}")
        if declared_fmt and declared_fmt != detected:
            report.add_check(
                "extension_matches_content",
                False,
                f"declared {declared_fmt}, content {detected}",
            )
            raise UnsupportedFormatError(
                f"File extension '.{ext}' does not match the actual content ({detected}).",
                details={"declared_format": declared_fmt, "detected_format": detected},
            )
        report.add_check("extension_matches_content", True, f"{declared_fmt} == {detected}")


def validate_upload(
    data: bytes | None,
    filename: str | None,
    *,
    field_name: str = "image",
    settings: Settings | None = None,
    raise_on_error: bool = True,
) -> tuple[ValidationReport, LoadedImage | None]:
    """Run structural + content validation for one upload.

    Returns the report and the loaded image (``None`` when invalid and
    ``raise_on_error=False``).  With ``raise_on_error=True`` (API default) an
    :class:`AppError` is raised for hard failures so the HTTP layer can map it
    to the correct status code.
    """
    settings = settings or get_settings()
    # The report must only ever expose a neutralised file name: the raw client
    # value may contain path segments (path traversal) or personal names.
    report = ValidationReport(
        field_name=field_name,
        filename=sanitize_filename(filename, default=f"{field_name}.bin"),
    )

    try:
        check_structural(data, filename, field_name=field_name, settings=settings, report=report)
        loaded = load_image_bytes(
            data, field_name=field_name, filename=filename, settings=settings
        )
    except AppError as exc:
        report.valid = False
        report.error = exc.to_dict()
        report.add_check("content_decode", False, exc.message)
        if raise_on_error:
            raise
        return report, None

    dec = loaded.decoded
    report.valid = True
    report.width = dec.width
    report.height = dec.height
    report.megapixels = dec.megapixels
    report.exif_orientation = dec.exif_orientation
    report.exif_orientation_applied = dec.exif_orientation_applied
    report.decoded_bytes = dec.decoded_bytes
    report.detected_format = dec.source_format
    report.add_check(
        "dimension_limit",
        True,
        f"{dec.width}x{dec.height} (max {settings.max_dimension} px)",
    )
    report.add_check(
        "pixel_limit",
        True,
        f"{dec.width * dec.height} / {settings.max_pixels} pixels",
    )
    report.add_check(
        "decode_memory",
        True,
        f"{dec.decoded_bytes // (1024 * 1024)} MB / {settings.max_decoded_mb} MB",
    )
    report.add_check(
        "exif_orientation",
        True,
        f"tag {dec.exif_orientation}, applied={dec.exif_orientation_applied}",
    )

    if dec.exif_orientation_applied:
        report.warnings.append(
            "EXIF orientation was applied; the pixel buffer differs from the stored scan order."
        )
    if min(dec.width, dec.height) < 64:
        report.warnings.append(
            f"Image is very small ({dec.width}x{dec.height}); "
            "face detection and texture analysis may be unreliable."
        )
    if dec.decoded_bytes > settings.max_decoded_bytes * 0.5:
        report.warnings.append(
            "Large decoded image; processing will use more memory than usual."
        )

    return report, loaded
