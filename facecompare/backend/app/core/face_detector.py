"""Face detection (Phase 2) — classical Haar/LBP cascades only.

Detector interface
------------------
:class:`FaceDetector` is the replaceable interface; the concrete backends are
:class:`HaarCascadeDetector` (primary) and :class:`LBPCascadeDetector` (used
only when this OpenCV build ships an LBP cascade file).

Design rules enforced here
--------------------------
* **No invented confidence.** Haar cascades do not expose a calibrated
  probability, so none is reported. Instead we report *reproducibility*:
  ``preset_agreement`` is the fraction of parameter presets that returned the
  accepted face, and ``distinct_cascades`` counts how many different cascade
  files agreed. Both are exact counts over a documented preset list.
* **0 / 1 / many is explicit.** Zero faces raises ``FACE_NOT_FOUND``; more
  than one accepted face raises ``MULTIPLE_FACES`` and asks for a single-face
  image. The detector never silently picks one of several faces.
* **Multi-scale.** Detection runs on an auto-enhanced, downscaled pyramid and
  boxes are mapped back to full resolution, so small and large inputs behave
  the same and the CPU cost stays bounded.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from typing import Any, Iterable

import cv2
import numpy as np

from app.config import Settings, get_settings
from app.core.preprocessing import (
    ImageQualityReport,
    assess_quality,
    auto_enhance,
    to_gray,
)
from app.utils.errors import FaceNotFoundError, MultipleFacesError

#: Longest side used for the detection pyramid (pixels).
DETECT_MAX_DIM = 900

#: Minimum overlap for two boxes to be considered the same face.
IOU_THRESHOLD = 0.25

#: (cascade file, scaleFactor, minNeighbors) presets. Candidate clusters need
#: repeated preset/cascade support plus a minimum size or relative-size check.
PRESETS: tuple[tuple[str, float, int], ...] = (
    ("haarcascade_frontalface_default.xml", 1.1, 5),
    ("haarcascade_frontalface_default.xml", 1.05, 4),
    ("haarcascade_frontalface_alt2.xml", 1.1, 5),
    ("haarcascade_frontalface_alt2.xml", 1.05, 4),
    ("haarcascade_frontalface_alt.xml", 1.1, 4),
)


def cascade_directory() -> str:
    """Directory holding the cascade XML resources shipped with OpenCV."""
    return getattr(cv2.data, "haarcascades", "")


def available_cascades() -> list[str]:
    """Cascade files present in this OpenCV build (sorted)."""
    directory = cascade_directory()
    if not directory:
        return []
    try:
        return sorted(
            name
            for name in os.listdir(directory)
            if name.endswith(".xml") and os.path.isfile(os.path.join(directory, name))
        )
    except OSError:
        return []


def lbp_available() -> bool:
    """True when an LBP frontal-face cascade resource exists."""
    return bool(cascade_directory()) and os.path.isfile(
        os.path.join(cascade_directory(), "lbpcascade_frontalface.xml")
    )


# --- geometry helpers -------------------------------------------------------
def iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    """Intersection-over-union of two ``(x, y, w, h)`` boxes."""
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ix = max(0, min(ax + aw, bx + bw) - max(ax, bx))
    iy = max(0, min(ay + ah, by + bh) - max(ay, by))
    inter = ix * iy
    union = aw * ah + bw * bh - inter
    return float(inter / union) if union > 0 else 0.0


def box_center(box: tuple[int, int, int, int]) -> tuple[float, float]:
    x, y, w, h = box
    return (x + w / 2.0, y + h / 2.0)


@dataclass
class DetectionCluster:
    """A group of boxes that all refer to the same candidate face."""

    members: list[tuple[int, int, int, int]] = field(default_factory=list)
    cascades: set[str] = field(default_factory=set)
    preset_indices: set[int] = field(default_factory=set)

    @property
    def bbox(self) -> tuple[int, int, int, int]:
        """Median member box — robust to a single outlier preset."""
        arr = np.array(self.members, dtype=np.float64)
        med = np.median(arr, axis=0)
        return tuple(int(round(v)) for v in med)  # type: ignore[return-value]

    @property
    def area(self) -> int:
        _, _, w, h = self.bbox
        return int(w * h)

    @property
    def distinct_cascades(self) -> int:
        return len(self.cascades)

    @property
    def preset_hits(self) -> int:
        return len(self.preset_indices)


@dataclass
class DetectionResult:
    """Everything the API reports about one detected face."""

    found: bool
    count: int
    bbox: tuple[int, int, int, int] | None
    image_width: int
    image_height: int
    method: str
    cascade_files: list[str]
    detector_requested: str
    detector_used: str
    preset_agreement: float
    distinct_cascades: int
    preset_hits: int
    selection_rule: str
    relative: dict[str, float]
    quality: ImageQualityReport
    passed_quality_checks: bool
    notes: list[str] = field(default_factory=list)
    rejected_clusters: list[dict[str, Any]] = field(default_factory=list)

    @property
    def face_width(self) -> int | None:
        return self.bbox[2] if self.bbox else None

    @property
    def face_height(self) -> int | None:
        return self.bbox[3] if self.bbox else None

    def to_dict(self) -> dict[str, Any]:
        x, y, w, h = self.bbox if self.bbox else (0, 0, 0, 0)
        return {
            "found": self.found,
            "count": self.count,
            "bbox": (
                {"x": x, "y": y, "width": w, "height": h} if self.found else None
            ),
            "face_width": self.face_width,
            "face_height": self.face_height,
            "relative_position": self.relative,
            "method": self.method,
            "detector_requested": self.detector_requested,
            "detector_used": self.detector_used,
            "cascade_files": self.cascade_files,
            # reproducibility of the detection, NOT a confidence probability
            "preset_agreement": self.preset_agreement,
            "preset_hits": self.preset_hits,
            "distinct_cascades": self.distinct_cascades,
            "selection_rule": self.selection_rule,
            "image_width": self.image_width,
            "image_height": self.image_height,
            "passed_quality_checks": self.passed_quality_checks,
            "quality": self.quality.to_dict(),
            "notes": self.notes,
            "rejected_clusters": self.rejected_clusters,
            "confidence_probability": None,
        }


class BaseDetector:
    """Replaceable detector interface."""

    name = "base"
    cascade_file = ""

    def __init__(self, cascade_file: str | None = None) -> None:
        path = cascade_directory()
        target = cascade_file or self.cascade_file
        self.cascade = cv2.CascadeClassifier(os.path.join(path, target)) if path else cv2.CascadeClassifier()
        self.loaded = not self.cascade.empty()
        self.cascade_path = os.path.join(path, target) if path else ""

    def run(self, gray: np.ndarray, scale: float) -> list[tuple[int, int, int, int]]:
        """Detect faces on a grayscale image; boxes are in that image's pixels."""
        if not self.loaded or gray.size == 0:
            return []
        min_side = max(24, int(min(gray.shape[:2]) * 0.05))
        boxes = self.cascade.detectMultiScale(
            gray,
            scaleFactor=scale,
            minNeighbors=4,
            minSize=(min_side, min_side),
            flags=cv2.CASCADE_SCALE_IMAGE,
        )
        return [(int(x), int(y), int(w), int(h)) for (x, y, w, h) in boxes]


class HaarCascadeDetector(BaseDetector):
    """Primary detector: OpenCV Haar frontal-face cascades."""

    name = "haar"
    cascade_file = "haarcascade_frontalface_default.xml"


class LBPCascadeDetector(BaseDetector):
    """Optional detector — only usable when OpenCV ships the LBP cascade."""

    name = "lbp"
    cascade_file = "lbpcascade_frontalface.xml"


def _scale_for_detection(
    gray: np.ndarray, max_dim: int = DETECT_MAX_DIM
) -> tuple[np.ndarray, float]:
    """Downscale large inputs for the pyramid; returns (image, scale_factor).

    ``scale_factor`` multiplies detection-pixel boxes to get full-resolution
    boxes (1.0 when no resize happened).
    """
    h, w = gray.shape[:2]
    longest = max(h, w)
    if longest <= max_dim:
        return gray, 1.0
    factor = max_dim / float(longest)
    resized = cv2.resize(
        gray,
        (max(1, int(round(w * factor))), max(1, int(round(h * factor)))),
        interpolation=cv2.INTER_AREA,
    )
    return resized, 1.0 / factor


class FaceDetector:
    """High-level detection pipeline used by the API and the CLI."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self._detectors: dict[str, BaseDetector] = {}
        self.notes: list[str] = []

    # -- detector selection -------------------------------------------------
    def _build_detectors(self) -> list[BaseDetector]:
        requested = self.settings.detector
        notes: list[str] = []
        if requested == "lbp":
            if lbp_available():
                self._detectors.setdefault("lbp", LBPCascadeDetector())
                return [self._detectors["lbp"]]
            notes.append(
                "LBP cascade resource is not present in this OpenCV build; "
                "fell back to the Haar cascade."
            )
        default = self._detectors.setdefault("haar", HaarCascadeDetector())
        if not default.loaded:
            raise FaceNotFoundError(  # pragma: no cover - environment failure
                "No cascade resource could be loaded from the OpenCV installation.",
                details={"cascade_directory": cascade_directory()},
            )
        self.notes = notes
        return [default]

    # -- clustering ---------------------------------------------------------
    @staticmethod
    def _cluster(
        boxes_with_origin: Iterable[tuple[tuple[int, int, int, int], str, int]],
    ) -> list[DetectionCluster]:
        """Greedy clustering: a box joins the first cluster it overlaps enough."""
        clusters: list[DetectionCluster] = []
        ordered = sorted(boxes_with_origin, key=lambda item: -item[0][2] * item[0][3])
        for box, cascade_name, preset_index in ordered:
            target: DetectionCluster | None = None
            for cluster in clusters:
                if iou(box, cluster.bbox) >= IOU_THRESHOLD:
                    target = cluster
                    break
            if target is None:
                target = DetectionCluster()
                clusters.append(target)
            target.members.append(box)
            target.cascades.add(cascade_name)
            target.preset_indices.add(preset_index)
        return clusters

    @staticmethod
    def _accept(
        clusters: list[DetectionCluster], image_shape: tuple[int, int]
    ) -> tuple[list[DetectionCluster], list[DetectionCluster]]:
        """Split clusters into accepted faces and rejected candidates.

        Acceptance rule (documented, deterministic):
          1. supported by at least two distinct cascades and a face-sized
             region (≥ 15 % of the short image side),
          2. reported by at least three presets *and* large — area ≥ 50 % of the
             largest candidate (catches a face only one cascade sees), or
          3. fallback: ≥ 2 preset hits and area ≥ 15 % of the short image side
             squared (used when only one cascade file is available).
        """
        if not clusters:
            return [], []
        max_area = max(c.area for c in clusters) if clusters else 0
        short = min(image_shape[:2])
        accepted: list[DetectionCluster] = []
        rejected: list[DetectionCluster] = []
        for cluster in clusters:
            rule = None
            face_sized = cluster.area >= 0.15 * short * short
            if cluster.distinct_cascades >= 2 and face_sized:
                rule = "two_cascades_agree"
            elif cluster.preset_hits >= 3 and max_area > 0 and cluster.area >= 0.5 * max_area:
                rule = "three_presets_and_large"
            elif cluster.preset_hits >= 2 and face_sized:
                rule = "single_cascade_fallback"
            if rule:
                cluster_member = cluster  # keep for reporting
                object.__setattr__(cluster, "_rule", rule)  # type: ignore[attr-defined]
                accepted.append(cluster_member)
            else:
                rejected.append(cluster)
        return accepted, rejected

    # -- public API ---------------------------------------------------------
    def detect_all(self, array: np.ndarray) -> list[DetectionResult]:
        """Run detection and return **one result per accepted face**.

        Never raises for 0/many faces — callers use this to inspect counts.
        """
        self.notes = []
        detectors = self._build_detectors()
        image_h, image_w = array.shape[:2]
        gray = to_gray(array)
        working, scale = _scale_for_detection(gray)
        enhanced, enhancement = auto_enhance(working)

        raw: list[tuple[tuple[int, int, int, int], str, int]] = []
        for preset_index, (cascade_name, factor, _neighbors) in enumerate(PRESETS):
            if not os.path.isfile(os.path.join(cascade_directory(), cascade_name)):
                continue
            detector = self._detectors.get(cascade_name) or BaseDetector(cascade_name)
            self._detectors[cascade_name] = detector
            for box in detector.run(enhanced, factor):
                x, y, w, h = box
                mapped = (
                    int(round(x * scale)),
                    int(round(y * scale)),
                    int(round(w * scale)),
                    int(round(h * scale)),
                )
                raw.append((mapped, cascade_name, preset_index))

        clusters = self._cluster(raw)
        accepted, rejected = self._accept(clusters, (image_h, image_w))

        results: list[DetectionResult] = []
        total_presets = len(PRESETS)
        for cluster in accepted:
            bbox = cluster.bbox
            x, y, w, h = bbox
            face_roi_gray = gray[max(y, 0) : y + h, max(x, 0) : x + w]
            eyes = self._detect_eyes(face_roi_gray, offset=(max(x, 0), max(y, 0)))
            quality = assess_quality(
                gray, bbox, eye_centres=eyes, enhancement=enhancement
            )
            results.append(
                DetectionResult(
                    found=True,
                    count=len(accepted),
                    bbox=bbox,
                    image_width=image_w,
                    image_height=image_h,
                    method="+".join(d.name for d in detectors) or "haar",
                    cascade_files=sorted(cluster.cascades),
                    detector_requested=self.settings.detector,
                    detector_used=detectors[0].name,
                    preset_agreement=round(cluster.preset_hits / total_presets, 3),
                    distinct_cascades=cluster.distinct_cascades,
                    preset_hits=cluster.preset_hits,
                    selection_rule=getattr(cluster, "_rule", "unknown"),
                    relative={
                        "x": round(x / max(image_w, 1), 4),
                        "y": round(y / max(image_h, 1), 4),
                        "width": round(w / max(image_w, 1), 4),
                        "height": round(h / max(image_h, 1), 4),
                    },
                    quality=quality,
                    passed_quality_checks=quality.passed,
                    notes=list(self.notes),
                    rejected_clusters=[
                        {
                            "bbox": {
                                "x": c.bbox[0],
                                "y": c.bbox[1],
                                "width": c.bbox[2],
                                "height": c.bbox[3],
                            },
                            "preset_hits": c.preset_hits,
                            "distinct_cascades": c.distinct_cascades,
                            "reason": "insufficient cross-cascade support",
                        }
                        for c in rejected
                    ],
                )
            )
        return results

    def _detect_eyes(
        self, face_gray: np.ndarray, offset: tuple[int, int]
    ) -> list[tuple[float, float]]:
        """Eye centres inside the face crop (used for the pose proxy only)."""
        if face_gray.size == 0:
            return []
        path = cascade_directory()
        eye_path = os.path.join(path, "haarcascade_eye.xml")
        if not os.path.isfile(eye_path):
            return []
        classifier = self._detectors.get("eye")
        if classifier is None:
            classifier = BaseDetector("haarcascade_eye.xml")
            self._detectors["eye"] = classifier
        h, w = face_gray.shape[:2]
        boxes = classifier.run(face_gray, 1.1)
        # keep detections in the upper 60 % of the face, largest first
        candidates = [
            (bx, by, bw, bh)
            for (bx, by, bw, bh) in boxes
            if by + bh / 2.0 <= h * 0.65 and bw >= w * 0.12
        ]
        candidates.sort(key=lambda b: -(b[2] * b[3]))
        centres = [
            (offset[0] + bx + bw / 2.0, offset[1] + by + bh / 2.0)
            for (bx, by, bw, bh) in candidates[:4]
        ]
        # at most two eyes: the two largest that are horizontally separated
        if len(centres) >= 2:
            left = min(centres, key=lambda p: p[0])
            right = max(centres, key=lambda p: p[0])
            if abs(right[0] - left[0]) >= w * 0.15:
                return [left, right]
        return centres

    def detect(self, array: np.ndarray) -> DetectionResult:
        """Detect exactly one face or raise a structured error.

        Raises:
            FaceNotFoundError: no accepted face.
            MultipleFacesError: more than one accepted face — the API must ask
                for a single-face image instead of silently choosing one.
        """
        results = self.detect_all(array)
        if not results:
            raise FaceNotFoundError(
                "No face was detected in the image. Use a clear, front-facing "
                "photograph with the face visible and reasonably lit.",
                details={
                    "detected_faces": 0,
                    "detector": self.settings.detector,
                    "cascades_available": len(available_cascades()),
                    "image": {
                        "width": int(array.shape[1]),
                        "height": int(array.shape[0]),
                    },
                },
            )
        if len(results) > 1:
            raise MultipleFacesError(
                f"{len(results)} faces were detected. Please upload an image "
                "containing exactly one face.",
                details={
                    "detected_faces": len(results),
                    "boxes": [
                        {
                            "x": r.bbox[0],
                            "y": r.bbox[1],
                            "width": r.bbox[2],
                            "height": r.bbox[3],
                        }
                        for r in results
                        if r.bbox
                    ],
                },
            )
        return results[0]


def detect_face(array: np.ndarray, settings: Settings | None = None) -> DetectionResult:
    """Module-level convenience wrapper."""
    return FaceDetector(settings).detect(array)
