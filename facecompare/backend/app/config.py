"""Application configuration (Phase 1).

Every setting has a documented default and can be overridden through an
environment variable so the same code runs on a developer laptop, in CI and in
the sandbox without editing source.  Values are read once and cached; use
``get_settings.cache_clear()`` in tests after mutating ``os.environ``.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Mapping

# --- Limits: these are privacy and resource guards, not tuning knobs --------

#: Maximum accepted upload size per image (bytes).  Spec: 10 MB.
DEFAULT_MAX_UPLOAD_BYTES = 10 * 1024 * 1024

#: Longest side accepted for a decoded image, in pixels.
DEFAULT_MAX_DIMENSION = 8000

#: Total pixel ceiling — guards against decompression bombs (a 200k x 200k PNG
#: is only a few MB on disk but would allocate ~160 GB when decoded).
DEFAULT_MAX_PIXELS = 40_000_000

#: Ceiling for the decoded buffer (width * height * 4 bytes), in megabytes.
DEFAULT_MAX_DECODED_MB = 256

#: Formats accepted after *content* sniffing (not extension matching).
SUPPORTED_FORMATS: tuple[str, ...] = ("JPEG", "PNG", "WEBP")

#: File extensions we allow the client to name, mapped to the Pillow format.
EXTENSION_TO_FORMAT: dict[str, str] = {
    ".jpg": "JPEG",
    ".jpeg": "JPEG",
    ".png": "PNG",
    ".webp": "WEBP",
}


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def load_dotenv(path: Path) -> None:
    """Tiny ``KEY=VALUE`` loader (no external dependency).

    Existing environment variables always win so real secrets stay out of the
    repository.
    """
    if not path.is_file():
        return
    try:
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, value = line.partition("=")
            key = key.strip()
            value = value.split("#", 1)[0].strip().strip('"').strip("'")
            if key and key not in os.environ:
                os.environ[key] = value
    except OSError:
        return


@dataclass(frozen=True)
class Settings:
    """Immutable runtime configuration."""

    app_name: str = "FaceCompare"
    app_version: str = "0.1.0"
    environment: str = "development"

    # --- image limits ---
    max_upload_bytes: int = DEFAULT_MAX_UPLOAD_BYTES
    max_dimension: int = DEFAULT_MAX_DIMENSION
    max_pixels: int = DEFAULT_MAX_PIXELS
    max_decoded_mb: int = DEFAULT_MAX_DECODED_MB

    # --- runtime ---
    request_timeout_s: float = 60.0
    max_concurrency: int = 2
    log_level: str = "INFO"
    api_url: str = "http://127.0.0.1:8000"

    # --- temp file handling ---
    temp_dir: str = ""
    keep_temp: bool = False

    # --- detection (Phase 2 values, present from Phase 1 for one config path) ---
    detector: str = "haar"
    min_face_ratio: float = 0.08

    supported_formats: tuple[str, ...] = SUPPORTED_FORMATS
    extension_to_format: dict[str, str] = field(
        default_factory=lambda: dict(EXTENSION_TO_FORMAT)
    )

    @property
    def max_decoded_bytes(self) -> int:
        """Decoded-buffer ceiling expressed in bytes."""
        return self.max_decoded_mb * 1024 * 1024

    @property
    def temp_root(self) -> Path | None:
        """Explicit temp root when configured, otherwise ``None`` (system temp)."""
        return Path(self.temp_dir) if self.temp_dir else None


def _build_settings() -> Settings:
    load_dotenv(Path(__file__).resolve().parents[2] / ".env")
    return Settings(
        app_name=os.environ.get("FACECOMPARE_APP_NAME", "FaceCompare"),
        app_version=os.environ.get("FACECOMPARE_APP_VERSION", "0.1.0"),
        environment=os.environ.get("FACECOMPARE_ENV", "development"),
        max_upload_bytes=_env_int(
            "FACECOMPARE_MAX_UPLOAD_BYTES", DEFAULT_MAX_UPLOAD_BYTES
        ),
        max_dimension=_env_int("FACECOMPARE_MAX_DIMENSION", DEFAULT_MAX_DIMENSION),
        max_pixels=_env_int("FACECOMPARE_MAX_PIXELS", DEFAULT_MAX_PIXELS),
        max_decoded_mb=_env_int("FACECOMPARE_MAX_DECODED_MB", DEFAULT_MAX_DECODED_MB),
        request_timeout_s=_env_float("FACECOMPARE_REQUEST_TIMEOUT_S", 60.0),
        max_concurrency=max(1, _env_int("FACECOMPARE_MAX_CONCURRENCY", 2)),
        log_level=os.environ.get("FACECOMPARE_LOG_LEVEL", "INFO").upper(),
        api_url=os.environ.get(
            "FACECOMPARE_API_URL", "http://127.0.0.1:8000"
        ).rstrip("/"),
        temp_dir=os.environ.get("FACECOMPARE_TEMP_DIR", "").strip(),
        keep_temp=_env_bool("FACECOMPARE_KEEP_TEMP", False),
        detector=os.environ.get("FACECOMPARE_DETECTOR", "haar").strip().lower(),
        min_face_ratio=_env_float("FACECOMPARE_MIN_FACE_RATIO", 0.08),
    )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Cached settings accessor."""
    return _build_settings()
