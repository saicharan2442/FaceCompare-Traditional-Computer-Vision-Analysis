"""Command-line entry point used by the web layer (decision D-005).

When the standalone FastAPI server is not running, the web tier spawns::

    python3 -m app.cli validate --file /tmp/xyz.jpg --field image

which executes exactly the same validation code as the HTTP endpoint and
prints one JSON document on stdout.  Exit codes: ``0`` success, ``2`` expected
application error, ``1`` unexpected failure.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path
from typing import Any

from app import __version__
from app.config import get_settings
from app.core.comparison_engine import PIPELINE_STAGES, compare_images
from app.core.face_detector import FaceDetector
from app.core.image_loader import load_image_bytes
from app.core.image_validator import validate_upload
from app.schemas.request import ComparisonOptions
from app.utils.errors import AppError


def _emit(payload: dict[str, Any], exit_code: int) -> int:
    sys.stdout.write(json.dumps(payload, separators=(",", ":")))
    sys.stdout.flush()
    return exit_code


def cmd_validate(args: argparse.Namespace) -> int:
    settings = get_settings()
    path = Path(args.file)
    try:
        data = path.read_bytes()
    except OSError as exc:
        return _emit(
            {
                "success": False,
                "error": {
                    "code": "BAD_REQUEST",
                    "message": f"Could not read the temporary upload: {exc.strerror}",
                },
            },
            2,
        )

    try:
        report, _ = validate_upload(
            data,
            args.filename or path.name,
            field_name=args.field,
            settings=settings,
            raise_on_error=True,
        )
    except AppError as exc:
        return _emit({"success": False, "error": exc.to_dict()}, 2)

    return _emit(
        {
            "success": True,
            "status": "VALID",
            "image": report.to_dict(),
            "warnings": report.warnings,
            "engine": {"service": "FaceCompare", "version": __version__},
        },
        0,
    )


def cmd_detect(args: argparse.Namespace) -> int:
    """Validate + detect the face in a file, printing one JSON document."""
    settings = get_settings()
    path = Path(args.file)
    try:
        data = path.read_bytes()
    except OSError as exc:
        return _emit(
            {
                "success": False,
                "error": {
                    "code": "BAD_REQUEST",
                    "message": f"Could not read the temporary upload: {exc.strerror}",
                },
            },
            2,
        )

    started = time.perf_counter()
    try:
        loaded = load_image_bytes(
            data, field_name="image", filename=args.filename or path.name, settings=settings
        )
        detector = FaceDetector(settings)
        result = detector.detect(loaded.array)
    except AppError as exc:
        return _emit({"success": False, "error": exc.to_dict()}, 2)

    elapsed_ms = round((time.perf_counter() - started) * 1000, 2)
    return _emit(
        {
            "success": True,
            "status": "DETECTED",
            "detection": result.to_dict(),
            "performance": {"processing_time_ms": elapsed_ms},
            "warnings": list(result.notes),
            "engine": {"service": "FaceCompare", "version": __version__},
        },
        0,
    )


def cmd_info(_: argparse.Namespace) -> int:
    settings = get_settings()
    return _emit(
        {
            "success": True,
            "service": settings.app_name,
            "version": __version__,
            "limits": {
                "max_upload_bytes": settings.max_upload_bytes,
                "max_dimension": settings.max_dimension,
                "max_pixels": settings.max_pixels,
                "max_decoded_mb": settings.max_decoded_mb,
                "supported_formats": list(settings.supported_formats),
            },
            "default_options": ComparisonOptions().model_dump(),
            "privacy": {
                "images_leave_machine": False,
                "persisted_by_default": False,
                "external_ai_apis": False,
                "neural_face_models": False,
            },
            "pipeline": PIPELINE_STAGES,
        },
        0,
    )


def cmd_compare(args: argparse.Namespace) -> int:
    """Compare two image files, printing one JSON document."""
    settings = get_settings()
    try:
        payload = compare_images(
            Path(args.file1).read_bytes(),
            args.filename1 or Path(args.file1).name,
            Path(args.file2).read_bytes(),
            args.filename2 or Path(args.file2).name,
            settings,
        )
    except AppError as exc:
        return _emit({"success": False, "error": exc.to_dict()}, 2)
    return _emit(payload, 0)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python3 -m app.cli",
        description="FaceCompare local command line entry point",
    )
    parser.add_argument("--version", action="version", version=__version__)
    sub = parser.add_subparsers(dest="command", required=True)

    validate = sub.add_parser("validate", help="Validate one image file")
    validate.add_argument("--file", required=True, help="Path to the image bytes")
    validate.add_argument("--field", default="image", help="Logical field name")
    validate.add_argument("--filename", default="", help="Original client file name")
    validate.set_defaults(func=cmd_validate)

    detect = sub.add_parser("detect", help="Detect the face in one image file")
    detect.add_argument("--file", required=True, help="Path to the image bytes")
    detect.add_argument("--filename", default="", help="Original client file name")
    detect.set_defaults(func=cmd_detect)

    compare = sub.add_parser("compare", help="Compare one face from each image")
    compare.add_argument("--file1", required=True, help="First image path")
    compare.add_argument("--file2", required=True, help="Second image path")
    compare.add_argument("--filename1", default="", help="First original client filename")
    compare.add_argument("--filename2", default="", help="Second original client filename")
    compare.set_defaults(func=cmd_compare)

    info = sub.add_parser("info", help="Print service metadata as JSON")
    info.set_defaults(func=cmd_info)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except AppError as exc:  # pragma: no cover - defensive
        return _emit({"success": False, "error": exc.to_dict()}, 2)
    except Exception as exc:  # pragma: no cover - defensive
        traceback.print_exc(file=sys.stderr)
        return _emit(
            {
                "success": False,
                "error": {
                    "code": "INTERNAL_ERROR",
                    "message": "Unexpected failure in the local pipeline.",
                    "details": {"type": type(exc).__name__},
                },
            },
            1,
        )


if __name__ == "__main__":
    raise SystemExit(main())
