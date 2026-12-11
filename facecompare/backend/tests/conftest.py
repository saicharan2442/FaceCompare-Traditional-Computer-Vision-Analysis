"""Shared fixtures: synthetic images used only for validation unit tests.

These fixtures are *not* evidence of real-world identification accuracy — they
exercise image I/O, limits and error paths (see PROCESS.md §Phase 8).
"""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pytest
from PIL import Image


def _gradient(width: int, height: int, seed: int = 0) -> np.ndarray:
    """Deterministic RGB gradient (compresses well, no random bulk)."""
    rng = np.random.default_rng(seed)
    x = np.linspace(0, 255, width, dtype=np.uint8)[None, :]
    y = np.linspace(0, 255, height, dtype=np.uint8)[:, None]
    base = np.zeros((height, width, 3), dtype=np.uint8)
    base[..., 0] = x
    base[..., 1] = y
    base[..., 2] = (x // 2 + y // 2).astype(np.uint8)
    noise = rng.integers(0, 12, size=(height, width, 3), dtype=np.uint8)
    return np.clip(base.astype(np.int16) + noise, 0, 255).astype(np.uint8)


@pytest.fixture
def rgb_array() -> np.ndarray:
    return _gradient(320, 240)


@pytest.fixture
def png_bytes(rgb_array: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    Image.fromarray(rgb_array, "RGB").save(buffer, format="PNG")
    return buffer.getvalue()


@pytest.fixture
def jpeg_bytes(rgb_array: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    Image.fromarray(rgb_array, "RGB").save(buffer, format="JPEG", quality=92)
    return buffer.getvalue()


@pytest.fixture
def webp_bytes(rgb_array: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    Image.fromarray(rgb_array, "RGB").save(buffer, format="WEBP", quality=90)
    return buffer.getvalue()


@pytest.fixture
def png_with_exif_orientation() -> bytes:
    """JPEG carrying EXIF orientation 6 (rotate 90° CW on display)."""
    array = _gradient(400, 200, seed=7)
    image = Image.fromarray(array, "RGB")
    exif = image.getexif()
    exif[274] = 6
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", exif=exif, quality=92)
    return buffer.getvalue()


@pytest.fixture
def truncated_png(png_bytes: bytes) -> bytes:
    """A PNG header followed by garbage — decodes as a signature, then fails."""
    return png_bytes[:40] + b"\x00\x01\x02corrupted-tail"


@pytest.fixture
def fake_png_text() -> bytes:
    """A '.png' name with text content: signature check must reject it."""
    return b"this is definitely not an image, just plain text\n" * 40


@pytest.fixture
def gif_bytes(rgb_array: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    Image.fromarray(rgb_array, "RGB").save(buffer, format="GIF")
    return buffer.getvalue()


@pytest.fixture
def oversized_dimensions_png() -> bytes:
    """8100 px wide image — exceeds the 8000 px per-side limit, small file."""
    array = _gradient(8100, 64, seed=3)
    buffer = io.BytesIO()
    Image.fromarray(array, "RGB").save(buffer, format="PNG", optimize=True)
    return buffer.getvalue()


@pytest.fixture
def oversized_payload_jpeg() -> bytes:
    """11 MB payload that passes the signature check but fails the size cap."""
    import os

    return b"\xff\xd8\xff\xe0" + os.urandom(11 * 1024 * 1024)


@pytest.fixture
def tiny_png() -> bytes:
    """16x16 image — valid but too small to detect a face (warning path)."""
    buffer = io.BytesIO()
    Image.fromarray(_gradient(16, 16, seed=11), "RGB").save(buffer, format="PNG")
    return buffer.getvalue()


# --- real photographic fixtures (generated for this project, not a biometric
# --- dataset; they exercise detection only and are never used to claim accuracy)
_FIXTURES = Path(__file__).parent / "fixtures"


def _load_rgb(name: str) -> np.ndarray:
    image = Image.open(_FIXTURES / name).convert("RGB")
    return np.asarray(image, dtype=np.uint8)


@pytest.fixture(scope="session")
def face_single() -> np.ndarray:
    """One adult, front-facing, evenly lit — must yield exactly one face."""
    return _load_rgb("face-single.jpg")


@pytest.fixture(scope="session")
def face_double() -> np.ndarray:
    """Two adults side by side — must be rejected as a multi-face image."""
    return _load_rgb("face-double.jpg")


@pytest.fixture(scope="session")
def gradient_image() -> np.ndarray:
    """No face at all: a deterministic smooth gradient."""
    x = np.linspace(0, 255, 640, dtype=np.uint8)
    y = np.linspace(0, 255, 480, dtype=np.uint8)
    base = np.tile(x, (480, 1))
    array = np.zeros((480, 640, 3), dtype=np.uint8)
    array[..., 0] = base
    array[..., 1] = y[:, None]
    array[..., 2] = ((base.astype(np.uint16) + y[:, None].astype(np.uint16)) // 2).astype(
        np.uint8
    )
    return array


@pytest.fixture
def clean_temp_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Isolate the temp store so cleanup assertions are deterministic."""
    from app.config import get_settings
    from app.utils import security

    monkeypatch.setenv("FACECOMPARE_TEMP_DIR", str(tmp_path))
    get_settings.cache_clear()
    yield tmp_path
    get_settings.cache_clear()
    del security  # module retained; settings rebuilt on next access
