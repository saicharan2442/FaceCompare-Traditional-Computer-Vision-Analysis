"""Phase 1 — upload validation tests (structural + content checks)."""

from __future__ import annotations

import dataclasses

import pytest

from app.config import get_settings
from app.core.image_validator import validate_upload
from app.utils.errors import (
    AppError,
    CorruptImageError,
    EmptyUploadError,
    ImageDimensionError,
    MissingFileError,
    PayloadTooLargeError,
    UnsupportedFormatError,
)


def _codes(report) -> dict[str, bool]:  # noqa: ANN001
    return {c["check"]: c["passed"] for c in report.checks}


def test_valid_png_passes_all_checks(png_bytes: bytes) -> None:
    report, loaded = validate_upload(png_bytes, "portrait.png", field_name="image1")
    assert report.valid is True
    assert loaded is not None
    checks = _codes(report)
    assert checks["field_present"] and checks["non_empty"] and checks["size_limit"]
    assert checks["content_signature"] and checks["dimension_limit"]
    assert report.width == 320 and report.height == 240
    assert report.error is None


def test_valid_jpeg_and_webp_pass(
    jpeg_bytes: bytes, webp_bytes: bytes
) -> None:
    for data, name in ((jpeg_bytes, "a.jpeg"), (webp_bytes, "b.webp")):
        report, _ = validate_upload(data, name, field_name="image")
        assert report.valid, report.error


def test_missing_field_raises() -> None:
    with pytest.raises(MissingFileError):
        validate_upload(None, "a.png", field_name="image1")


def test_empty_file_raises() -> None:
    with pytest.raises(EmptyUploadError) as excinfo:
        validate_upload(b"", "a.png", field_name="image1")
    assert excinfo.value.http_status == 400
    assert excinfo.value.code == "EMPTY_UPLOAD"


def test_wrong_extension_rejected() -> None:
    with pytest.raises(UnsupportedFormatError) as excinfo:
        validate_upload(b"\x89PNG\r\n\x1a\n....", "notes.txt", field_name="image")
    assert excinfo.value.details["extension"] == ".txt"


def test_extension_content_mismatch_rejected(png_bytes: bytes) -> None:
    with pytest.raises(UnsupportedFormatError) as excinfo:
        validate_upload(png_bytes, "actually-a-png.jpg", field_name="image")
    assert excinfo.value.details["declared_format"] == "JPEG"
    assert excinfo.value.details["detected_format"] == "PNG"


def test_non_image_content_rejected(fake_png_text: bytes) -> None:
    with pytest.raises(UnsupportedFormatError) as excinfo:
        validate_upload(fake_png_text, "text.png", field_name="image")
    assert excinfo.value.details["reason"] == "unknown_signature"


def test_corrupted_image_rejected(truncated_png: bytes) -> None:
    # signature says PNG, decode fails -> corrupt (or unsupported if the tail
    # cannot even be parsed); both are hard failures with a structured code.
    with pytest.raises(AppError) as excinfo:
        validate_upload(truncated_png, "broken.png", field_name="image")
    assert excinfo.value.code in {"CORRUPT_IMAGE", "UNSUPPORTED_FORMAT"}


def test_unsupported_format_rejected(gif_bytes: bytes) -> None:
    with pytest.raises(UnsupportedFormatError):
        validate_upload(gif_bytes, "anim.gif", field_name="image")


def test_size_limit_rejected(oversized_payload_jpeg: bytes) -> None:
    with pytest.raises(PayloadTooLargeError) as excinfo:
        validate_upload(oversized_payload_jpeg, "huge.jpg", field_name="image")
    assert excinfo.value.details["byte_size"] > get_settings().max_upload_bytes


def test_dimension_limit_rejected(oversized_dimensions_png: bytes) -> None:
    with pytest.raises(ImageDimensionError) as excinfo:
        validate_upload(oversized_dimensions_png, "wide.png", field_name="image")
    assert excinfo.value.code == "IMAGE_TOO_LARGE"
    assert excinfo.value.details["width"] == 8100


def test_pixel_ceiling_rejected(png_bytes: bytes) -> None:
    tight = dataclasses.replace(get_settings(), max_pixels=1_000)
    with pytest.raises(ImageDimensionError) as excinfo:
        validate_upload(png_bytes, "a.png", field_name="image", settings=tight)
    assert excinfo.value.code == "IMAGE_TOO_MANY_PIXELS"


def test_decoded_memory_ceiling_rejected(png_bytes: bytes) -> None:
    # 0 MB ceiling => every image exceeds the decoded-memory budget
    tight = dataclasses.replace(get_settings(), max_decoded_mb=0)
    with pytest.raises(ImageDimensionError) as excinfo:
        validate_upload(png_bytes, "a.png", field_name="image", settings=tight)
    assert excinfo.value.code == "IMAGE_MEMORY_LIMIT"


def test_soft_failure_returns_report_when_not_raising(
    gif_bytes: bytes,
) -> None:
    report, loaded = validate_upload(
        gif_bytes, "anim.gif", field_name="image", raise_on_error=False
    )
    assert loaded is None
    assert report.valid is False
    assert report.error is not None
    assert report.error["code"] == "UNSUPPORTED_FORMAT"
    # the report records which check failed rather than failing silently
    assert any(not c["passed"] for c in report.checks)
    assert {c["check"] for c in report.failed_checks} & {
        "extension_whitelist",
        "content_signature",
        "content_decode",
    }


def test_small_image_produces_warning(tiny_png: bytes) -> None:
    report, _ = validate_upload(tiny_png, "tiny.png", field_name="image")
    assert report.valid is True
    assert any("very small" in w for w in report.warnings)


def test_exif_warning_reported(png_with_exif_orientation: bytes) -> None:
    report, _ = validate_upload(
        png_with_exif_orientation, "rotated.jpg", field_name="image"
    )
    assert report.valid is True
    assert report.exif_orientation == 6
    assert report.exif_orientation_applied is True
    assert any("EXIF" in w for w in report.warnings)


def test_report_serialises_to_json(png_bytes: bytes) -> None:
    import json

    report, _ = validate_upload(png_bytes, "portrait.png", field_name="image1")
    payload = report.to_dict()
    assert json.loads(json.dumps(payload))["valid"] is True
    assert payload["detected_format"] == "PNG"
    assert payload["byte_size"] == len(png_bytes)


def test_error_never_contains_pixel_data(fake_png_text: bytes) -> None:
    with pytest.raises(AppError) as excinfo:
        validate_upload(fake_png_text, "x.png", field_name="image")
    text = str(excinfo.value.to_dict())
    assert "PNG" not in text.replace("Supported formats: JPG, JPEG, PNG, WEBP.", "")
    assert excinfo.value.http_status in {400, 413, 415, 422}
