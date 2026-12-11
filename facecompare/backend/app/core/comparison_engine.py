"""Pairwise visual comparison using classical image measurements only."""

from __future__ import annotations

import time
from typing import Any

import cv2
import numpy as np
from skimage.metrics import structural_similarity

from app.config import Settings, get_settings
from app.core.face_detector import FaceDetector, DetectionResult
from app.core.image_loader import LoadedImage, load_image_bytes
from app.schemas.request import DEFAULT_THRESHOLDS

PIPELINE_STAGES = [
    "validate",
    "detect_faces",
    "normalize_face_regions",
    "compare_structure",
    "compare_color_distribution",
    "fuse_scores",
    "report",
]


def _assess_visual_score(score: float) -> str:
    if score >= DEFAULT_THRESHOLDS["high"]:
        return "LIKELY_SAME_PERSON"
    return "LIKELY_DIFFERENT_PERSON"


def _face_region(image: LoadedImage, detection: DetectionResult) -> np.ndarray:
    if detection.bbox is None:
        raise ValueError("A face bounding box is required for comparison.")
    x, y, width, height = detection.bbox
    margin_x = round(width * 0.08)
    margin_y = round(height * 0.08)
    left = max(0, x - margin_x)
    top = max(0, y - margin_y)
    right = min(image.width, x + width + margin_x)
    bottom = min(image.height, y + height + margin_y)
    return image.array[top:bottom, left:right]


def _normalized_gray(region: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(region, cv2.COLOR_RGB2GRAY)
    return cv2.resize(gray, (160, 160), interpolation=cv2.INTER_AREA)


def _histogram_similarity(first: np.ndarray, second: np.ndarray) -> float:
    channel_scores = []
    for channel in range(3):
        first_hist = cv2.calcHist([first], [channel], None, [32], [0, 256])
        second_hist = cv2.calcHist([second], [channel], None, [32], [0, 256])
        cv2.normalize(first_hist, first_hist, alpha=1, norm_type=cv2.NORM_L1)
        cv2.normalize(second_hist, second_hist, alpha=1, norm_type=cv2.NORM_L1)
        channel_scores.append(
            float(cv2.compareHist(first_hist, second_hist, cv2.HISTCMP_INTERSECT))
        )
    return float(np.mean(channel_scores))


def compare_images(
    image1_bytes: bytes,
    image1_filename: str,
    image2_bytes: bytes,
    image2_filename: str,
    settings: Settings | None = None,
) -> dict[str, Any]:
    """Validate, detect and compare exactly one face in each image."""
    started = time.perf_counter()
    settings = settings or get_settings()

    image1 = load_image_bytes(
        image1_bytes, field_name="image1", filename=image1_filename, settings=settings
    )
    image2 = load_image_bytes(
        image2_bytes, field_name="image2", filename=image2_filename, settings=settings
    )

    detector = FaceDetector(settings)
    detection1 = detector.detect(image1.array)
    detection2 = detector.detect(image2.array)

    region1 = _face_region(image1, detection1)
    region2 = _face_region(image2, detection2)
    normalized1 = cv2.resize(region1, (160, 160), interpolation=cv2.INTER_AREA)
    normalized2 = cv2.resize(region2, (160, 160), interpolation=cv2.INTER_AREA)

    gray1 = _normalized_gray(region1)
    gray2 = _normalized_gray(region2)
    structural_score = float(
        np.clip(
            (structural_similarity(gray1, gray2, data_range=255) + 1.0) / 2.0,
            0.0,
            1.0,
        )
    )
    color_score = _histogram_similarity(normalized1, normalized2)
    visual_score = 100.0 * (0.7 * structural_score + 0.3 * color_score)
    assessment = _assess_visual_score(visual_score)

    warnings = list(dict.fromkeys(detection1.notes + detection2.notes))
    if detection1.rejected_clusters or detection2.rejected_clusters:
        warnings.append(
            "A small, low-support face-like region was excluded from detection; "
            "confirm each image contains only the intended face."
        )
    if not detection1.passed_quality_checks or not detection2.passed_quality_checks:
        warnings.append(
            "One or both images did not pass all face-quality checks; interpret this visual score cautiously."
        )

    elapsed_ms = round((time.perf_counter() - started) * 1000, 2)
    return {
        "success": True,
        "status": "COMPARED",
        "comparison": {
            "visual_similarity_score": round(visual_score, 2),
            "score_scale": "0-100",
            "score_is_calibrated": False,
            "same_person_assessment": {
                "label": assessment,
                "calibrated": False,
                "thresholds": {
                    "likely_same_at_or_above": DEFAULT_THRESHOLDS["high"],
                },
            },
            "identity_probability": None,
            "interpretation": (
                "Uncalibrated visual similarity from normalized face-region "
                "structure and color histograms; identity is not established."
            ),
            "methods": [
                {
                    "key": "structural_similarity",
                    "score": round(structural_score * 100, 2),
                    "weight": 0.7,
                },
                {
                    "key": "color_histogram_intersection",
                    "score": round(color_score * 100, 2),
                    "weight": 0.3,
                },
            ],
            "images": [
                {
                    "filename": image1.filename,
                    "width": image1.width,
                    "height": image1.height,
                    "face_bbox": detection1.to_dict()["bbox"],
                    "quality_passed": detection1.passed_quality_checks,
                },
                {
                    "filename": image2.filename,
                    "width": image2.width,
                    "height": image2.height,
                    "face_bbox": detection2.to_dict()["bbox"],
                    "quality_passed": detection2.passed_quality_checks,
                },
            ],
        },
        "completed_stages": list(PIPELINE_STAGES),
        "performance": {"processing_time_ms": elapsed_ms},
        "warnings": warnings,
    }
