"""Phase 1 — image loader and utility tests."""

from __future__ import annotations

import pytest

from app.config import get_settings
from app.core.image_loader import load_image_bytes
from app.utils.errors import (
    CorruptImageError,
    EmptyUploadError,
    ImageDimensionError,
    MissingFileError,
    PayloadTooLargeError,
    UnsupportedFormatError,
)
from app.utils.image_utils import sniff_format
from app.utils.security import TempImageStore, sanitize_filename


# --- content sniffing -------------------------------------------------------
@pytest.mark.parametrize(
    ("payload", "expected"),
    [
        (b"\xff\xd8\xff\xe0hello", "JPEG"),
        (b"\x89PNG\r\n\x1a\nrest", "PNG"),
        (b"RIFF\x24\x00\x00\x00WEBPVP8 ", "WEBP"),
        (b"GIF89a....", "GIF"),
        (b"BM\x36\x00", "BMP"),
        (b"not an image at all", None),
        (b"", None),
    ],
)
def test_sniff_format(payload: bytes, expected: str | None) -> None:
    assert sniff_format(payload) == expected


# --- loader limits ----------------------------------------------------------
def test_loader_rejects_missing_field() -> None:
    with pytest.raises(MissingFileError):
        load_image_bytes(None, field_name="image1")


def test_loader_rejects_empty_file(png_bytes: bytes) -> None:
    with pytest.raises(EmptyUploadError):
        load_image_bytes(b"", field_name="image1", filename="a.png")


def test_loader_rejects_oversized_payload(oversized_payload_jpeg: bytes) -> None:
    with pytest.raises(PayloadTooLargeError) as excinfo:
        load_image_bytes(
            oversized_payload_jpeg, field_name="image1", filename="huge.jpg"
        )
    assert excinfo.value.http_status == 413
    assert excinfo.value.details["max_upload_bytes"] == get_settings().max_upload_bytes


def test_loader_rejects_unsupported_content(fake_png_text: bytes) -> None:
    with pytest.raises(UnsupportedFormatError):
        load_image_bytes(fake_png_text, field_name="image1", filename="notes.png")


def test_loader_rejects_gif(gif_bytes: bytes) -> None:
    with pytest.raises(UnsupportedFormatError) as excinfo:
        load_image_bytes(gif_bytes, field_name="image1", filename="anim.gif")
    assert excinfo.value.details["detected_format"] == "GIF"


def test_loader_rejects_truncated_png(truncated_png: bytes) -> None:
    # signature matches, but the tail is garbage: Pillow cannot decode it
    with pytest.raises((CorruptImageError, UnsupportedFormatError)):
        load_image_bytes(truncated_png, field_name="image1", filename="broken.png")


def test_loader_rejects_too_many_pixels(png_bytes: bytes) -> None:
    import dataclasses

    tight = dataclasses.replace(get_settings(), max_pixels=1_000)
    with pytest.raises(ImageDimensionError) as excinfo:
        load_image_bytes(
            png_bytes, field_name="image1", filename="a.png", settings=tight
        )
    assert excinfo.value.code == "IMAGE_TOO_MANY_PIXELS"


def test_loader_rejects_excessive_dimensions(oversized_dimensions_png: bytes) -> None:
    with pytest.raises(ImageDimensionError) as excinfo:
        load_image_bytes(
            oversized_dimensions_png, field_name="image1", filename="wide.png"
        )
    assert excinfo.value.details["width"] == 8100


def test_loader_decodes_valid_png(png_bytes: bytes) -> None:
    loaded = load_image_bytes(png_bytes, field_name="image1", filename="ok.png")
    assert loaded.array.shape == (240, 320, 3)
    assert loaded.array.dtype.name == "uint8"
    assert loaded.source_format == "PNG"
    assert loaded.metadata()["filename"] == "ok.png"


def test_loader_accepts_every_supported_format(
    png_bytes: bytes, jpeg_bytes: bytes, webp_bytes: bytes
) -> None:
    for data, name, fmt in (
        (png_bytes, "a.png", "PNG"),
        (jpeg_bytes, "b.jpg", "JPEG"),
        (webp_bytes, "c.webp", "WEBP"),
    ):
        loaded = load_image_bytes(data, field_name="image1", filename=name)
        assert loaded.source_format == fmt


def test_exif_orientation_is_applied(png_with_exif_orientation: bytes) -> None:
    loaded = load_image_bytes(
        png_with_exif_orientation, field_name="image1", filename="rotated.jpg"
    )
    # Stored 400x200 with orientation 6 -> displayed 200x400
    assert (loaded.width, loaded.height) == (200, 400)
    assert loaded.decoded.exif_orientation == 6
    assert loaded.decoded.exif_orientation_applied is True


# --- filename safety --------------------------------------------------------
@pytest.mark.parametrize(
    ("raw", "safe"),
    [
        ("../../etc/passwd", "passwd"),
        ("..\\..\\windows\\system32\\cmd.exe", "cmd.exe"),
        (".hidden.png", "hidden.png"),
        ("", "upload"),
        (None, "upload"),
        ("a" * 300 + ".png", None),  # length-capped, checked below
    ],
)
def test_sanitize_filename(raw: str | None, safe: str | None) -> None:
    result = sanitize_filename(raw, default="upload")
    assert "/" not in result and "\\" not in result
    assert not result.startswith(".")
    assert len(result) <= 120
    if safe is not None:
        assert result == safe


# --- temp store -------------------------------------------------------------
def test_temp_store_writes_random_names_and_cleans_up(clean_temp_dir) -> None:
    with TempImageStore() as store:
        path = store.write(b"\x89PNG\r\n\x1a\n", suffix=".png")
        assert path.is_file()
        assert path.parent == store.root
        assert "facecompare-" in store.root.name
        assert path.name != "image.png"  # never the client-supplied name
        assert len(list(clean_temp_dir.iterdir())) == 1
    assert list(clean_temp_dir.iterdir()) == []


def test_temp_store_cleanup_is_idempotent(clean_temp_dir) -> None:
    store = TempImageStore()
    store.__enter__()
    store.write(b"abc")
    store.cleanup()
    store.cleanup()
    assert list(clean_temp_dir.iterdir()) == []
    store.__exit__(None, None, None)


def test_temp_store_rejects_unsafe_suffix(clean_temp_dir) -> None:
    with TempImageStore() as store:
        path = store.write(b"x", suffix="../../evil.sh")
        assert path.suffix == ".bin"
