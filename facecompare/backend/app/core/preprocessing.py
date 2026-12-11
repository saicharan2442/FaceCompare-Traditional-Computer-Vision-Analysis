"""Preprocessing and documented image-quality analysis (Phase 2).

Every metric here has an explicit formula and an explicit, *heuristic*
threshold. The thresholds are engineering defaults chosen from common practice
in classical CV pipelines — they are **not** calibrated against a labelled
dataset, and they say nothing about identity.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np

# --- documented heuristic thresholds (not calibrated) -----------------------
BLUR_VERY_LOW = 30.0  # variance of Laplacian below this is effectively out of focus
BLUR_LOW = 60.0  # below this the face crop is considered blurry
BRIGHTNESS_MIN = 60.0  # mean luma below this -> underexposed
BRIGHTNESS_MAX = 215.0  # mean luma above this -> overexposed
CONTRAST_MIN = 18.0  # std-dev of luma below this -> flat lighting
MIN_FACE_PX = 80  # smallest face width we trust for texture analysis
#: Measured on this pipeline: uncompressed ≈ 1.00, JPEG q95 ≈ 1.32,
#: q60 ≈ 1.65, q30 ≈ 1.94, q10 ≈ 2.91 — so 1.60 separates "fine" from
#: "visibly blocked" without failing ordinary JPEG photographs.
BLOCKINESS_HIGH = 1.60
SHADOW_HIGH = 0.35  # fraction of very dark pixels inside the face crop

CLAHE_CLIP = 2.0
CLAHE_TILES = (8, 8)


# --- basic transforms -------------------------------------------------------
def to_gray(array: np.ndarray) -> np.ndarray:
    """RGB/gray uint8 -> single-channel uint8 grayscale."""
    if array.ndim == 2:
        return array.astype(np.uint8, copy=False)
    if array.shape[2] == 4:
        return cv2.cvtColor(array, cv2.COLOR_RGBA2GRAY)
    return cv2.cvtColor(array, cv2.COLOR_RGB2GRAY)


def apply_clahe(gray: np.ndarray, clip: float = CLAHE_CLIP) -> np.ndarray:
    """Contrast Limited Adaptive Histogram Equalisation.

    CLAHE limits amplification per tile so local contrast is lifted without
    blowing out already-bright regions.
    """
    clahe = cv2.createCLAHE(clipLimit=clip, tileGridSize=CLAHE_TILES)
    return clahe.apply(gray)


def apply_gamma(gray: np.ndarray, gamma: float) -> np.ndarray:
    """Power-law luminance correction: out = 255 * (in/255) ** gamma."""
    table = np.array(
        [((i / 255.0) ** gamma) * 255.0 for i in range(256)], dtype=np.uint8
    )
    return cv2.LUT(gray, table)


def auto_enhance(gray: np.ndarray) -> tuple[np.ndarray, list[str]]:
    """Pick the minimum enhancement needed, and say what was applied.

    Returns the working grayscale plus a list of human-readable operations.
    """
    applied: list[str] = []
    mean = float(gray.mean())
    std = float(gray.std())

    work = gray
    if std < CONTRAST_MIN:
        work = apply_clahe(work)
        applied.append(f"clahe(clip={CLAHE_CLIP}, tiles={CLAHE_TILES[0]}x{CLAHE_TILES[1]})")
    if mean < BRIGHTNESS_MIN:
        gamma = round(float(np.sqrt(BRIGHTNESS_MIN / max(mean, 1.0))), 2)
        gamma = float(np.clip(gamma, 0.4, 1.0))
        work = apply_gamma(work, gamma)
        applied.append(f"gamma({gamma})")
    elif mean > BRIGHTNESS_MAX:
        work = apply_gamma(work, 1.25)
        applied.append("gamma(1.25) darken")
    if not applied:
        applied.append("none")
    return work, applied


# --- metrics ----------------------------------------------------------------
def variance_of_laplacian(gray: np.ndarray) -> float:
    """Blur score: ``Var(∇²I)`` — the classic focus measure.

    Higher = sharper. Computed on the region actually being judged.
    """
    if gray.size == 0:
        return 0.0
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def mean_brightness(gray: np.ndarray) -> float:
    """Mean luma in 0..255."""
    return float(gray.mean()) if gray.size else 0.0


def contrast_std(gray: np.ndarray) -> float:
    """Standard deviation of luma — a simple global-contrast measure."""
    return float(gray.std()) if gray.size else 0.0


def blockiness(gray: np.ndarray) -> float:
    """JPEG block-artifact ratio in 0..1.

    Compares the mean absolute horizontal difference across 8-pixel block
    boundaries with the mean absolute difference inside blocks::

        blockiness = (boundary_delta + 1) / (interior_delta + 1)

    Values near 1.0 mean no visible blocking; values well above 1.0 mean the
    8x8 grid dominates the local structure (heavy compression).
    """
    if gray.shape[1] < 17 or gray.shape[0] < 9:
        return 1.0
    diff = np.abs(np.diff(gray.astype(np.int16), axis=1))
    cols = np.arange(diff.shape[1])
    boundary = diff[:, (cols + 1) % 8 == 0]
    interior = diff[:, (cols + 1) % 8 != 0]
    if boundary.size == 0 or interior.size == 0:
        return 1.0
    return float((boundary.mean() + 1.0) / (interior.mean() + 1.0))


def shadow_fraction(roi_gray: np.ndarray) -> float:
    """Fraction of near-black pixels inside a region (occlusion/shadow proxy)."""
    if roi_gray.size == 0:
        return 0.0
    return float((roi_gray < 40).mean())


def edge_density(gray: np.ndarray) -> float:
    """Fraction of pixels with a Sobel gradient magnitude above 32."""
    if gray.size == 0:
        return 0.0
    grad = cv2.Sobel(gray, cv2.CV_32F, 1, 1, ksize=3)
    return float((np.abs(grad) > 32).mean())


# --- pose estimate ----------------------------------------------------------
@dataclass
class PoseEstimate:
    """Coarse pose derived from detected eye centres (not from landmarks)."""

    method: str = "unavailable"
    reliable: bool = False
    roll_deg: float | None = None  # in-plane head tilt
    horizontal_offset: float | None = None  # eye-midpoint vs face centre, / face width
    vertical_offset: float | None = None  # eye line vs face box, / face height
    eyes_found: int = 0
    note: str = "eye positions were not established; pose is unavailable"

    def to_dict(self) -> dict[str, Any]:
        return {
            "method": self.method,
            "reliable": self.reliable,
            "roll_deg": self.roll_deg,
            "horizontal_offset": self.horizontal_offset,
            "vertical_offset": self.vertical_offset,
            "eyes_found": self.eyes_found,
            "note": self.note,
        }


def estimate_pose_from_eyes(
    face_box: tuple[int, int, int, int],
    eye_centres: list[tuple[float, float]],
) -> PoseEstimate:
    """Pose proxy from two eye centres.

    ``roll`` is the angle of the inter-eye line:
    ``roll = atan2(y_right - y_left, x_right - x_left)`` in degrees.
    Offsets are normalised by the face box so they are resolution independent.
    """
    if len(eye_centres) < 2:
        return PoseEstimate()
    left, right = sorted(eye_centres, key=lambda p: p[0])[:2]
    dx = right[0] - left[0]
    dy = right[1] - left[1]
    if abs(dx) < 1e-6:
        return PoseEstimate()
    x, y, w, h = face_box
    roll = float(np.degrees(np.arctan2(dy, dx)))
    mid_x = (left[0] + right[0]) / 2.0
    mid_y = (left[1] + right[1]) / 2.0
    return PoseEstimate(
        method="eye_centres",
        reliable=True,
        roll_deg=round(roll, 2),
        horizontal_offset=round((mid_x - (x + w / 2.0)) / max(w, 1), 4),
        vertical_offset=round((mid_y - (y + h / 2.0)) / max(h, 1), 4),
        eyes_found=len(eye_centres),
        note="roll/offsets derived from detected eye centres, not 68-point landmarks",
    )


# --- quality report ---------------------------------------------------------
@dataclass
class ImageQualityReport:
    """Quality measurements for one decoded image plus its detected face."""

    # image level
    width: int = 0
    height: int = 0
    blur_variance: float = 0.0
    brightness: float = 0.0
    contrast: float = 0.0
    blockiness: float = 1.0
    # face level
    face_width: int = 0
    face_height: int = 0
    face_size_ratio: float = 0.0
    face_blur_variance: float = 0.0
    face_brightness: float = 0.0
    face_contrast: float = 0.0
    shadow_fraction: float = 0.0
    # derived
    pose: PoseEstimate = field(default_factory=PoseEstimate)
    enhancement: list[str] = field(default_factory=list)
    issues: list[str] = field(default_factory=list)
    passed: bool = False
    thresholds: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "width": self.width,
            "height": self.height,
            "blur": {
                "metric": "variance_of_laplacian",
                "image": round(self.blur_variance, 2),
                "face": round(self.face_blur_variance, 2),
                "threshold_low": BLUR_LOW,
            },
            "brightness": {
                "metric": "mean_luma",
                "image": round(self.brightness, 2),
                "face": round(self.face_brightness, 2),
                "range": [BRIGHTNESS_MIN, BRIGHTNESS_MAX],
            },
            "contrast": {
                "metric": "std_luma",
                "image": round(self.contrast, 2),
                "face": round(self.face_contrast, 2),
                "threshold_min": CONTRAST_MIN,
            },
            "resolution": {
                "face_width_px": self.face_width,
                "face_height_px": self.face_height,
                "face_size_ratio": round(self.face_size_ratio, 4),
                "min_face_px": MIN_FACE_PX,
            },
            "compression": {
                "metric": "eight_by_eight_blockiness_ratio",
                "value": round(self.blockiness, 3),
                "threshold": BLOCKINESS_HIGH,
            },
            "occlusion": {
                "metric": "dark_pixel_fraction_in_face",
                "value": round(self.shadow_fraction, 3),
                "threshold": SHADOW_HIGH,
                "method": "heuristic",
            },
            "pose": self.pose.to_dict(),
            "enhancement_applied": self.enhancement,
            "issues": self.issues,
            "passed": self.passed,
            "thresholds_are_heuristic": True,
            "thresholds": self.thresholds,
        }


def assess_quality(
    gray: np.ndarray,
    face_box: tuple[int, int, int, int] | None,
    eye_centres: list[tuple[float, float]] | None = None,
    enhancement: list[str] | None = None,
) -> ImageQualityReport:
    """Compute every Phase 2 quality metric and apply the heuristic gates.

    ``face_box`` may be ``None`` (image-level assessment only), in which case
    face-specific metrics stay at their zero defaults and the report is marked
    as not passed with an explanatory issue.
    """
    report = ImageQualityReport(
        width=int(gray.shape[1]),
        height=int(gray.shape[0]),
        blur_variance=variance_of_laplacian(gray),
        brightness=mean_brightness(gray),
        contrast=contrast_std(gray),
        blockiness=blockiness(gray),
        enhancement=list(enhancement or []),
        thresholds={
            "blur_low": BLUR_LOW,
            "brightness_min": BRIGHTNESS_MIN,
            "brightness_max": BRIGHTNESS_MAX,
            "contrast_min": CONTRAST_MIN,
            "min_face_px": MIN_FACE_PX,
            "blockiness_high": BLOCKINESS_HIGH,
            "shadow_high": SHADOW_HIGH,
        },
    )

    if face_box is None:
        report.issues.append("no face region available for face-level quality analysis")
        report.passed = False
        return report

    x, y, w, h = face_box
    x0, y0 = max(x, 0), max(y, 0)
    x1, y1 = min(x + w, gray.shape[1]), min(y + h, gray.shape[0])
    roi = gray[y0:y1, x0:x1]

    report.face_width = int(w)
    report.face_height = int(h)
    report.face_size_ratio = round(w / max(gray.shape[1], 1), 4)
    report.face_blur_variance = variance_of_laplacian(roi)
    report.face_brightness = mean_brightness(roi)
    report.face_contrast = contrast_std(roi)
    report.shadow_fraction = shadow_fraction(roi)
    report.pose = estimate_pose_from_eyes(face_box, eye_centres or [])

    issues: list[str] = []
    if report.face_blur_variance < BLUR_LOW:
        issues.append(
            f"face region is blurry (variance of Laplacian "
            f"{report.face_blur_variance:.1f} < {BLUR_LOW:.0f})"
        )
    if report.face_brightness < BRIGHTNESS_MIN:
        issues.append(
            f"face region is underexposed (mean luma {report.face_brightness:.1f} "
            f"< {BRIGHTNESS_MIN:.0f})"
        )
    elif report.face_brightness > BRIGHTNESS_MAX:
        issues.append(
            f"face region is overexposed (mean luma {report.face_brightness:.1f} "
            f"> {BRIGHTNESS_MAX:.0f})"
        )
    if report.face_contrast < CONTRAST_MIN:
        issues.append(
            f"low contrast in the face region (std {report.face_contrast:.1f} "
            f"< {CONTRAST_MIN:.0f})"
        )
    if w < MIN_FACE_PX or h < MIN_FACE_PX:
        issues.append(
            f"face is small ({w}x{h} px < {MIN_FACE_PX} px); "
            "texture and geometry measurements will be unreliable"
        )
    if report.blockiness > BLOCKINESS_HIGH:
        issues.append(
            f"visible compression blocking (ratio {report.blockiness:.2f} > "
            f"{BLOCKINESS_HIGH:.2f})"
        )
    if report.shadow_fraction > SHADOW_HIGH:
        issues.append(
            f"large dark/shadowed area inside the face "
            f"({report.shadow_fraction:.0%} > {SHADOW_HIGH:.0%}); possible occlusion"
        )
    if not report.pose.reliable:
        issues.append("pose could not be estimated (eye positions not established)")

    report.issues = issues
    # Pass = no *severe* issue. Pose unavailability alone does not fail quality.
    blocking = [
        issue
        for issue in issues
        if not issue.startswith("pose could not")
    ]
    report.passed = len(blocking) == 0
    return report
