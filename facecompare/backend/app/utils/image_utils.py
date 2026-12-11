"""Low-level image helpers: content sniffing, safe decoding, EXIF handling.

Why sniff content instead of trusting the file name?  A file called
``portrait.png`` can contain anything.  We therefore check magic bytes first,
then let Pillow decode and confirm the *actual* format matches the whitelist.
"""

from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
from typing import Any

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from app.utils.errors import (
    CorruptImageError,
    EmptyUploadError,
    ImageDimensionError,
    UnsupportedFormatError,
)

# Pillow emits ``DecompressionBombWarning``/``DecompressionBombError`` past its
# own default of 89 M pixels.  We enforce our own (lower) ceiling first, but
# keep Pillow's guard enabled as a second line of defence.
Image.MAX_IMAGE_PIXELS = 200_000_000

#: Magic-byte signatures for the supported formats.
_SIGNATURES: tuple[tuple[bytes, str], ...] = (
    (b"\xff\xd8\xff", "JPEG"),
    (b"\x89PNG\r\n\x1a\n", "PNG"),
)


def sniff_format(data: bytes) -> str | None:
    """Return the format implied by the file signature, or ``None``.

    WEBP is RIFF-based: ``RIFF <size> WEBP``.
    """
    if not data:
        return None
    for signature, fmt in _SIGNATURES:
        if data.startswith(signature):
            return fmt
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "WEBP"
    if data[:6] in (b"GIF87a", b"GIF89a"):
        return "GIF"
    if data[:2] == b"BM":
        return "BMP"
    if data[:4] == b"\x00\x00\x01\x00":
        return "ICO"
    if data[:2] in (b"II", b"MM"):
        return "TIFF"
    if data[:4] == b"\x00\x00\x00\x0cjP  " or b"ftyp" in data[:16]:
        return "HEIC"
    return None


def read_exif_orientation(image: Image.Image) -> int:
    """Return the EXIF orientation tag (1..8), defaulting to 1 (normal)."""
    try:
        value = image.getexif().get(274, 1)  # 274 = Orientation
        return int(value) if value else 1
    except (AttributeError, ValueError, TypeError):
        return 1


@dataclass
class DecodedImage:
    """A validated, orientation-corrected image plus its provenance metadata."""

    pil: Image.Image
    array: np.ndarray  # H x W x 3, uint8, RGB
    source_format: str
    source_extension: str
    original_width: int
    original_height: int
    width: int
    height: int
    mode: str
    exif_orientation: int
    exif_orientation_applied: bool
    byte_size: int

    @property
    def decoded_bytes(self) -> int:
        """Memory actually held by the RGB buffer."""
        return int(self.array.nbytes)

    @property
    def megapixels(self) -> float:
        return round((self.width * self.height) / 1_000_000, 3)

    def metadata(self) -> dict[str, Any]:
        """JSON-safe description of the decoded image (no pixel data)."""
        return {
            "format": self.source_format,
            "extension": self.source_extension,
            "width": self.width,
            "height": self.height,
            "original_width": self.original_width,
            "original_height": self.original_height,
            "mode": self.mode,
            "channels": int(self.array.shape[2]) if self.array.ndim == 3 else 1,
            "megapixels": self.megapixels,
            "decoded_bytes": self.decoded_bytes,
            "byte_size": self.byte_size,
            "exif_orientation": self.exif_orientation,
            "exif_orientation_applied": self.exif_orientation_applied,
        }


def decode_image(
    data: bytes,
    *,
    extension: str = "",
    max_pixels: int,
    max_dimension: int,
    max_decoded_bytes: int,
) -> DecodedImage:
    """Decode ``data`` into an RGB ndarray, validating every safety limit.

    Order matters: cheap signature checks first, header-only dimension checks
    next (no full decode), and only then the actual pixel decode.
    """
    if not data:
        raise EmptyUploadError(
            "The uploaded file is empty (0 bytes).",
            details={"reason": "empty_file"},
        )

    sniffed = sniff_format(data)
    if sniffed is None:
        raise UnsupportedFormatError(
            "The file content is not a recognised image format.",
            details={"reason": "unknown_signature", "declared_extension": extension},
        )
    if sniffed not in ("JPEG", "PNG", "WEBP"):
        raise UnsupportedFormatError(
            f"Unsupported image format '{sniffed}'. Supported formats: JPG, JPEG, PNG, WEBP.",
            details={"detected_format": sniffed, "supported": ["JPG", "JPEG", "PNG", "WEBP"]},
        )

    try:
        probe = Image.open(BytesIO(data))
        probe_format = (probe.format or "").upper()
        width, height = probe.size
        mode = probe.mode
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise CorruptImageError(
            "The image could not be decoded; the file appears to be corrupted or truncated.",
            details={"reason": "decode_failed", "exception": type(exc).__name__},
        ) from exc

    if probe_format and probe_format != sniffed:
        # e.g. a PNG header claiming to be JPEG — treat as an invalid upload.
        raise UnsupportedFormatError(
            "The file signature and the decoded format do not match.",
            details={"signature_format": sniffed, "decoded_format": probe_format},
        )

    if width <= 0 or height <= 0:
        raise CorruptImageError(
            "The image reports invalid dimensions.",
            details={"width": width, "height": height},
        )
    if width > max_dimension or height > max_dimension:
        raise ImageDimensionError(
            f"Image dimensions {width}x{height} exceed the limit of {max_dimension} px per side.",
            code="IMAGE_TOO_LARGE",
            details={"width": width, "height": height, "max_dimension": max_dimension},
        )
    pixels = width * height
    if pixels > max_pixels:
        raise ImageDimensionError(
            f"Image has {pixels} pixels which exceeds the {max_pixels} pixel safety limit.",
            code="IMAGE_TOO_MANY_PIXELS",
            details={"pixels": pixels, "max_pixels": max_pixels},
        )
    decoded_bytes = pixels * 3
    if decoded_bytes > max_decoded_bytes:
        raise ImageDimensionError(
            f"Decoding this image would allocate {decoded_bytes // (1024 * 1024)} MB "
            f"(limit {max_decoded_bytes // (1024 * 1024)} MB).",
            code="IMAGE_MEMORY_LIMIT",
            details={"decoded_bytes": decoded_bytes, "max_decoded_bytes": max_decoded_bytes},
        )

    orientation = read_exif_orientation(probe)
    try:
        image = ImageOps.exif_transpose(probe) or probe
        # Force the full decode now so truncation is detected here, not later.
        image.load()
    except (OSError, ValueError, SyntaxError) as exc:
        raise CorruptImageError(
            "The image data is truncated or corrupted.",
            details={"reason": "truncated_data", "exception": type(exc).__name__},
        ) from exc
    finally:
        probe.close()

    applied = orientation not in (1, 0) and image.size != (width, height)
    if image.size != (width, height) and orientation in (1, 0):
        applied = False

    # Normalise to 3-channel RGB uint8 so every downstream algorithm sees the
    # same layout regardless of palette/alpha/CMYK input.
    if image.mode != "RGB":
        if image.mode in ("RGBA", "LA", "PA"):
            background = Image.new("RGB", image.size, (255, 255, 255))
            alpha = image.getchannel("A")
            background.paste(image.convert("RGBA"), mask=alpha)
            image = background
        else:
            image = image.convert("RGB")
    array = np.asarray(image, dtype=np.uint8)
    if array.ndim != 3 or array.shape[2] != 3:
        raise CorruptImageError(
            "The decoded image does not have the expected 3-channel layout.",
            details={"shape": list(array.shape)},
        )

    final_w, final_h = image.size
    if final_w > max_dimension or final_h > max_dimension or final_w * final_h > max_pixels:
        raise ImageDimensionError(
            "Image exceeds the safety limits after EXIF orientation was applied.",
            details={"width": final_w, "height": final_h, "max_dimension": max_dimension},
        )

    return DecodedImage(
        pil=image,
        array=array,
        source_format=sniffed,
        source_extension=(extension or "").lower().lstrip("."),
        original_width=width,
        original_height=height,
        width=final_w,
        height=final_h,
        mode=mode,
        exif_orientation=orientation,
        exif_orientation_applied=bool(applied),
        byte_size=len(data),
    )


def array_to_pil(array: np.ndarray) -> Image.Image:
    """Convert an RGB uint8 ndarray back to a Pillow image (for encoders/tests)."""
    if array.dtype != np.uint8:
        array = np.clip(array, 0, 255).astype(np.uint8)
    return Image.fromarray(array, mode="RGB")
