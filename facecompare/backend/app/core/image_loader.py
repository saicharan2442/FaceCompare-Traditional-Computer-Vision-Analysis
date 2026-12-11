"""High-level image loading: bytes → validated, decoded image object.

The loader is the single entry point every API path uses, so validation,
EXIF handling and safety limits can never be bypassed by a new endpoint.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from app.config import Settings, get_settings
from app.utils.errors import MissingFileError, PayloadTooLargeError
from app.utils.image_utils import DecodedImage, decode_image
from app.utils.security import sanitize_filename


@dataclass
class LoadedImage:
    """A validated upload plus its provenance."""

    field_name: str
    filename: str
    decoded: DecodedImage

    # -- convenience proxies ------------------------------------------------
    @property
    def array(self):  # type: ignore[no-untyped-def]
        """RGB uint8 ndarray, shape (H, W, 3)."""
        return self.decoded.array

    @property
    def width(self) -> int:
        return self.decoded.width

    @property
    def height(self) -> int:
        return self.decoded.height

    @property
    def source_format(self) -> str:
        return self.decoded.source_format

    def metadata(self) -> dict[str, Any]:
        meta = self.decoded.metadata()
        meta.update({"field": self.field_name, "filename": self.filename})
        return meta


def load_image_bytes(
    data: bytes | None,
    *,
    field_name: str,
    filename: str | None = None,
    settings: Settings | None = None,
) -> LoadedImage:
    """Validate and decode a single upload.

    Raises:
        MissingFileError: no bytes were provided for the field.
        PayloadTooLargeError: the upload exceeds ``max_upload_bytes``.
        UnsupportedFormatError / CorruptImageError / ImageDimensionError:
            raised by :func:`decode_image` for every other failure mode.
    """
    settings = settings or get_settings()
    if data is None:
        raise MissingFileError(
            f"Field '{field_name}' is required.",
            details={"field": field_name},
        )
    if len(data) == 0:
        from app.utils.errors import EmptyUploadError

        raise EmptyUploadError(
            f"Field '{field_name}' contains an empty file (0 bytes).",
            details={"field": field_name},
        )
    if len(data) > settings.max_upload_bytes:
        raise PayloadTooLargeError(
            f"Field '{field_name}' is {len(data)} bytes which exceeds the "
            f"{settings.max_upload_bytes} byte limit.",
            details={
                "field": field_name,
                "byte_size": len(data),
                "max_upload_bytes": settings.max_upload_bytes,
            },
        )

    safe_name = sanitize_filename(filename, default=f"{field_name}.bin")
    decoded = decode_image(
        data,
        extension=safe_name,
        max_pixels=settings.max_pixels,
        max_dimension=settings.max_dimension,
        max_decoded_bytes=settings.max_decoded_bytes,
    )
    return LoadedImage(field_name=field_name, filename=safe_name, decoded=decoded)
