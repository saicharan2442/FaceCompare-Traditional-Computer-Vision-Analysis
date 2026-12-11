"""Safe temporary storage for uploaded images (privacy by design).

Uploaded bytes live only inside a randomly named directory created for a single
request and are removed when the request finishes — on success *and* on
failure.  Nothing is persisted by default (decision D-006).

Path-safety rules enforced here:

* filenames are generated from ``secrets.token_hex`` — the client-supplied name
  is never used to build a path (no path traversal, no collisions);
* every written path is resolved and must stay inside the temp root.
"""

from __future__ import annotations

import os
import secrets
import shutil
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

from app.config import Settings, get_settings

_SAFE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bin"}


def sanitize_filename(name: str | None, *, default: str = "upload") -> str:
    """Strip directories and anything that is not a plain file name."""
    if not name:
        return default
    base = Path(name.replace("\\", "/")).name
    cleaned = "".join(ch for ch in base if ch.isalnum() or ch in "._- ").strip()
    cleaned = cleaned.lstrip(".") or default
    if len(cleaned) > 120:
        stem, dot, ext = cleaned.rpartition(".")
        cleaned = f"{stem[:100]}{dot}{ext[:16]}" if dot else cleaned[:100]
    return cleaned or default


@dataclass
class TempImageStore:
    """Per-request temporary directory with guaranteed cleanup."""

    _settings: Settings = field(default_factory=get_settings, repr=False)
    _root: Path | None = field(default=None, init=False)
    _files: list[Path] = field(default_factory=list, init=False)

    def __enter__(self) -> "TempImageStore":
        base = self._settings.temp_root
        base_str = str(base) if base else None
        if base_str:
            Path(base_str).mkdir(parents=True, exist_ok=True)
        self._root = Path(
            tempfile.mkdtemp(prefix="facecompare-", dir=base_str)
        ).resolve()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:  # noqa: ANN001
        self.cleanup()

    # -- properties ---------------------------------------------------------
    @property
    def root(self) -> Path:
        if self._root is None:
            raise RuntimeError("TempImageStore must be used as a context manager")
        return self._root

    # -- operations ---------------------------------------------------------
    def write(self, data: bytes, *, suffix: str = ".bin") -> Path:
        """Write bytes under a random name and return the resolved path."""
        if suffix not in _SAFE_SUFFIXES:
            suffix = ".bin"
        path = (self.root / f"{secrets.token_hex(16)}{suffix}").resolve()
        if self.root not in path.parents:
            raise ValueError("refusing to write outside the temp root")
        path.write_bytes(data)
        self._files.append(path)
        return path

    def cleanup(self) -> None:
        """Delete everything created by this request (idempotent)."""
        if self._settings.keep_temp:
            return
        for path in self._files:
            try:
                path.unlink(missing_ok=True)
            except OSError:
                pass
        self._files.clear()
        if self._root is not None:
            shutil.rmtree(self._root, ignore_errors=True)
            self._root = None


def count_temp_dirs(settings: Settings | None = None) -> int:
    """Number of live FaceCompare temp directories (used by cleanup tests)."""
    settings = settings or get_settings()
    base = settings.temp_root or Path(tempfile.gettempdir())
    try:
        return sum(
            1
            for entry in os.listdir(base)
            if entry.startswith("facecompare-") and (base / entry).is_dir()
        )
    except OSError:
        return 0


def iter_temp_dirs(settings: Settings | None = None) -> Iterator[Path]:
    """Yield live FaceCompare temp directories."""
    settings = settings or get_settings()
    base = settings.temp_root or Path(tempfile.gettempdir())
    try:
        for entry in sorted(os.listdir(base)):
            path = base / entry
            if entry.startswith("facecompare-") and path.is_dir():
                yield path
    except OSError:  # pragma: no cover
        return
