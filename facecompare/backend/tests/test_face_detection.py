"""Phase 2 — face detection and image-quality analysis tests.

The photographic fixtures in ``tests/fixtures/`` were generated for this
project and exist only to exercise detection, pose and quality code paths.
They are **not** a biometric dataset and are never used to claim accuracy.
"""

from __future__ import annotations

import dataclasses
import json

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.config import get_settings
from app.core.face_detector import (
    DETECT_MAX_DIM,
    DetectionCluster,
    FaceDetector,
    available_cascades,
    iou,
    lbp_available,
)
from app.core.preprocessing import (
    assess_quality,
    auto_enhance,
    blockiness,
    contrast_std,
    mean_brightness,
    to_gray,
    variance_of_laplacian,
)
from app.main import app
from app.utils.errors import FaceNotFoundError, MultipleFacesError


@pytest.fixture()
def client() -> TestClient:
    with TestClient(app) as test_client:
        yield test_client


# --- detector resources -----------------------------------------------------
def test_cascade_resources_present() -> None:
    cascades = available_cascades()
    assert any(name.startswith("haarcascade_frontalface") for name in cascades)
    assert "haarcascade_eye.xml" in cascades


def test_lbp_is_optional_and_reported() -> None:
    # LBP is optional: this OpenCV build ships no LBP cascade, and the detector
    # must fall back rather than pretend it ran.
    assert isinstance(lbp_available(), bool)


# --- the three face-count rules --------------------------------------------
def test_single_face_detected(face_single: np.ndarray) -> None:
    result = FaceDetector(get_settings()).detect(face_single)
    assert result.found is True
    assert result.count == 1
    x, y, w, h = result.bbox  # type: ignore[misc]
    assert w > 0 and h > 0
    assert 0 <= x < face_single.shape[1]
    assert 0 <= y < face_single.shape[0]
    assert x + w <= face_single.shape[1]
    assert y + h <= face_single.shape[0]
    # no invented probability anywhere in the payload
    payload = result.to_dict()
    assert payload["confidence_probability"] is None
    assert json.loads(json.dumps(payload))["bbox"]["width"] == w


def test_detection_reports_reproducibility_not_confidence(
    face_single: np.ndarray,
) -> None:
    result = FaceDetector(get_settings()).detect(face_single)
    payload = result.to_dict()
    assert 0.0 < payload["preset_agreement"] <= 1.0
    assert payload["preset_hits"] >= 1
    assert payload["distinct_cascades"] >= 1
    assert payload["method"] in {"haar", "lbp"}
    assert payload["selection_rule"] in {
        "two_cascades_agree",
        "three_presets_and_large",
        "single_cascade_fallback",
    }
    assert "confidence" not in payload  # no confidence field is invented


def test_relative_position_is_normalised(face_single: np.ndarray) -> None:
    result = FaceDetector(get_settings()).detect(face_single)
    rel = result.relative
    assert set(rel) == {"x", "y", "width", "height"}
    assert all(0.0 <= value <= 1.0 for value in rel.values())
    assert rel["x"] + rel["width"] <= 1.0001
    assert rel["y"] + rel["height"] <= 1.0001


def test_multiple_faces_are_rejected(face_double: np.ndarray) -> None:
    with pytest.raises(MultipleFacesError) as excinfo:
        FaceDetector(get_settings()).detect(face_double)
    assert excinfo.value.http_status == 422
    assert excinfo.value.details["detected_faces"] >= 2
    assert len(excinfo.value.details["boxes"]) >= 2
    assert "exactly one face" in excinfo.value.message


def test_zero_faces_are_rejected(gradient_image: np.ndarray) -> None:
    with pytest.raises(FaceNotFoundError) as excinfo:
        FaceDetector(get_settings()).detect(gradient_image)
    assert excinfo.value.http_status == 422
    assert excinfo.value.details["detected_faces"] == 0
    assert "No face was detected" in excinfo.value.message


def test_detect_all_does_not_raise(gradient_image, face_double) -> None:  # noqa: ANN001
    assert FaceDetector(get_settings()).detect_all(gradient_image) == []
    assert len(FaceDetector(get_settings()).detect_all(face_double)) >= 2


# --- image quality ----------------------------------------------------------
def test_low_light_image_is_detected_but_fails_quality(face_single: np.ndarray) -> None:
    dark = (face_single.astype(np.float32) * 0.20).astype(np.uint8)
    result = FaceDetector(get_settings()).detect(dark)
    assert result.found is True  # detection still works
    assert result.passed_quality_checks is False
    assert any("underexposed" in issue for issue in result.quality.issues)
    assert result.quality.brightness < 60


def test_blurry_image_is_flagged(face_single: np.ndarray) -> None:
    import cv2

    blurry = cv2.GaussianBlur(face_single, (31, 31), 0)
    result = FaceDetector(get_settings()).detect(blurry)
    assert result.found is True
    assert result.passed_quality_checks is False
    assert any("blurry" in issue for issue in result.quality.issues)
    sharp = variance_of_laplacian(to_gray(face_single))
    assert variance_of_laplacian(to_gray(blurry)) < sharp


def test_overexposed_image_is_flagged(face_single: np.ndarray) -> None:
    blown = np.clip(face_single.astype(np.int16) + 110, 0, 255).astype(np.uint8)
    result = FaceDetector(get_settings()).detect(blown)
    assert result.found is True
    assert result.passed_quality_checks is False
    assert any("overexposed" in issue for issue in result.quality.issues)


def test_pose_is_estimated_from_eyes(face_single: np.ndarray) -> None:
    result = FaceDetector(get_settings()).detect(face_single)
    pose = result.quality.pose
    assert pose.reliable is True
    assert pose.method == "eye_centres"
    assert pose.eyes_found >= 2
    assert pose.roll_deg is not None and abs(pose.roll_deg) < 45
    assert pose.note.startswith("roll/offsets derived from detected eye centres")


def test_pose_is_marked_unavailable_without_eyes(face_single: np.ndarray) -> None:
    dark = (face_single.astype(np.float32) * 0.20).astype(np.uint8)
    result = FaceDetector(get_settings()).detect(dark)
    if not result.quality.pose.reliable:
        assert result.quality.pose.method == "unavailable"
        assert any("pose could not be estimated" in i for i in result.quality.issues)
        # pose unavailability alone never fails the quality gate
        assert not any("pose" in i and "blurry" in i for i in result.quality.issues)


@pytest.mark.parametrize("width", [320, 480, 1600])
def test_varying_resolutions(face_single: np.ndarray, width: int) -> None:
    height = int(face_single.shape[0] * width / face_single.shape[1])
    resized = np.asarray(
        Image.fromarray(face_single).resize((width, height), Image.Resampling.LANCZOS)
    )
    result = FaceDetector(get_settings()).detect(resized)
    assert result.found is True
    assert result.image_width == width
    assert result.relative["width"] > 0.2  # face stays a substantial region
    assert result.bbox[2] <= width  # type: ignore[index]


def test_detection_runs_on_a_bounded_pyramid(face_single: np.ndarray) -> None:
    """Large inputs are downscaled for detection, boxes are mapped back."""
    from app.core.face_detector import _scale_for_detection
    from app.core.preprocessing import to_gray

    gray = to_gray(face_single)
    assert gray.shape[0] > DETECT_MAX_DIM
    small, scale = _scale_for_detection(gray)
    assert max(small.shape[:2]) == DETECT_MAX_DIM
    assert scale > 1.0  # detection pixels must be multiplied back up

    result = FaceDetector(get_settings()).detect(face_single)
    x, y, w, h = result.bbox  # type: ignore[misc]
    # coordinates come back in full-resolution space, not pyramid space
    assert result.image_height == face_single.shape[0]
    assert y + h <= result.image_height
    assert w > DETECT_MAX_DIM / 2  # pyramid-space box would have been ~344 px


def test_rotation_within_frontal_tolerance(face_single: np.ndarray) -> None:
    for degrees in (12, -12):
        rotated = np.asarray(
            Image.fromarray(face_single).rotate(
                degrees, expand=True, fillcolor=(128, 128, 128)
            )
        )
        result = FaceDetector(get_settings()).detect(rotated)
        assert result.found is True, f"rotation {degrees} deg should still detect"
        assert result.quality.pose.reliable is True


def test_extreme_angle_returns_an_explicit_error(face_single: np.ndarray) -> None:
    """A frontal cascade cannot see a 30° profile — it must say so, not guess."""
    rotated = np.asarray(
        Image.fromarray(face_single).rotate(30, expand=True, fillcolor=(128, 128, 128))
    )
    with pytest.raises(FaceNotFoundError):
        FaceDetector(get_settings()).detect(rotated)


def test_lbp_request_falls_back_when_resource_missing(face_single: np.ndarray) -> None:
    settings = dataclasses.replace(get_settings(), detector="lbp")
    result = FaceDetector(settings).detect(face_single)
    assert result.detector_requested == "lbp"
    if not lbp_available():
        assert result.detector_used == "haar"
        assert any("LBP cascade resource is not present" in n for n in result.notes)


# --- metric unit tests ------------------------------------------------------
def test_blockiness_separates_clean_from_heavy_compression() -> None:
    smooth = np.tile(np.linspace(0, 255, 512, dtype=np.uint8), (512, 1))
    assert blockiness(smooth) < 1.2

    import io

    from PIL import Image as PILImage

    original = np.asarray(PILImage.open(
        __import__("pathlib").Path(__file__).parent / "fixtures" / "face-single.jpg"
    ).convert("L"))
    buffer = io.BytesIO()
    PILImage.fromarray(original).save(buffer, format="JPEG", quality=10)
    heavy = np.asarray(
        PILImage.open(io.BytesIO(buffer.getvalue())).convert("L")
    )
    assert blockiness(heavy) > blockiness(original)
    assert blockiness(heavy) > 1.6


def test_blur_brightness_contrast_metrics() -> None:
    flat = np.full((64, 64), 128, dtype=np.uint8)
    assert mean_brightness(flat) == 128.0
    assert contrast_std(flat) == 0.0
    assert variance_of_laplacian(flat) == 0.0

    ramp = np.tile(np.linspace(0, 255, 64, dtype=np.uint8), (64, 1))
    assert contrast_std(ramp) > 50
    assert variance_of_laplacian(ramp) > 0


def test_auto_enhance_lifts_flat_low_contrast_image() -> None:
    flat = np.full((128, 128), 70, dtype=np.uint8)
    enhanced, applied = auto_enhance(flat)
    assert applied != ["none"]
    assert any(op.startswith("clahe") for op in applied)
    assert contrast_std(enhanced) >= contrast_std(flat)


def test_assess_quality_without_face_is_not_passed() -> None:
    gray = np.full((100, 100), 120, dtype=np.uint8)
    report = assess_quality(gray, None)
    assert report.passed is False
    assert any("no face region" in issue for issue in report.issues)
    payload = report.to_dict()
    assert payload["thresholds_are_heuristic"] is True
    assert json.dumps(payload)  # serialisable


def test_to_gray_handles_rgb_and_gray() -> None:
    rgb = np.zeros((8, 8, 3), dtype=np.uint8)
    assert to_gray(rgb).shape == (8, 8)
    gray = np.full((8, 8), 10, dtype=np.uint8)
    assert to_gray(gray) is gray or np.array_equal(to_gray(gray), gray)


def test_iou_helper() -> None:
    assert iou((0, 0, 10, 10), (0, 0, 10, 10)) == pytest.approx(1.0)
    assert iou((0, 0, 10, 10), (20, 20, 5, 5)) == 0.0
    assert 0.0 < iou((0, 0, 10, 10), (5, 0, 10, 10)) < 1.0


def test_small_two_preset_artifact_does_not_count_as_an_extra_face() -> None:
    main_face = DetectionCluster(
        members=[(140, 120, 340, 340)] * 5,
        cascades={"default", "alt", "alt2"},
        preset_indices={0, 1, 2, 3, 4},
    )
    small_artifact = DetectionCluster(
        members=[(480, 633, 106, 106)] * 2,
        cascades={"default", "alt2"},
        preset_indices={0, 2},
    )

    accepted, rejected = FaceDetector._accept(
        [main_face, small_artifact], image_shape=(808, 609)
    )

    assert accepted == [main_face]
    assert rejected == [small_artifact]


@pytest.mark.parametrize(
    ("score", "expected"),
    [
        (75.0, "LIKELY_SAME_PERSON"),
        (74.9, "LIKELY_DIFFERENT_PERSON"),
        (63.7, "LIKELY_DIFFERENT_PERSON"),
    ],
)
def test_comparison_assessment_threshold_bands(score: float, expected: str) -> None:
    from app.core.comparison_engine import _assess_visual_score

    assert _assess_visual_score(score) == expected


# --- API --------------------------------------------------------------------
def _upload(client: TestClient, array: np.ndarray, name: str = "frame.png") -> object:
    import io

    buffer = io.BytesIO()
    Image.fromarray(array).save(buffer, format="PNG")
    return client.post(
        "/api/v1/detect",
        files={"image": (name, buffer.getvalue(), "image/png")},
    )


def test_api_detect_single_face(client: TestClient, face_single: np.ndarray) -> None:
    response = _upload(client, face_single)
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["success"] is True
    detection = body["detection"]
    assert detection["found"] is True
    assert detection["bbox"]["width"] > 0
    assert detection["confidence_probability"] is None
    assert detection["passed_quality_checks"] in (True, False)
    assert "quality" in detection and "blur" in detection["quality"]
    assert body["performance"]["processing_time_ms"] >= 0


def test_api_detect_rejects_multiple_faces(
    client: TestClient, face_double: np.ndarray
) -> None:
    response = _upload(client, face_double)
    assert response.status_code == 422, response.text
    body = response.json()
    assert body["success"] is False
    assert body["error"]["code"] == "MULTIPLE_FACES"
    assert body["error"]["details"]["detected_faces"] >= 2
    assert len(body["error"]["details"]["boxes"]) >= 2


def test_api_detect_rejects_images_without_faces(
    client: TestClient, gradient_image: np.ndarray
) -> None:
    response = _upload(client, gradient_image)
    assert response.status_code == 422, response.text
    body = response.json()
    assert body["error"]["code"] == "FACE_NOT_FOUND"
    assert body["error"]["details"]["detected_faces"] == 0


def test_api_detect_still_validates_content(client: TestClient) -> None:
    response = client.post(
        "/api/v1/detect",
        files={"image": ("notes.txt", b"plain text", "text/plain")},
    )
    assert response.status_code == 415
    assert response.json()["error"]["code"] == "UNSUPPORTED_FORMAT"


def test_api_compare_returns_uncalibrated_visual_metrics(
    client: TestClient,
    png_bytes: bytes,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import SimpleNamespace

    class StubDetector:
        def __init__(self, _settings) -> None:
            pass

        def detect(self, _array) -> SimpleNamespace:
            return SimpleNamespace(
                bbox=(20, 20, 80, 80),
                notes=[],
                rejected_clusters=[],
                passed_quality_checks=True,
                to_dict=lambda: {
                    "bbox": {"x": 20, "y": 20, "width": 80, "height": 80}
                },
            )

    monkeypatch.setattr("app.core.comparison_engine.FaceDetector", StubDetector)
    image = ("same-face.png", png_bytes, "image/png")
    response = client.post(
        "/api/v1/compare",
        files={"image1": image, "image2": image},
    )
    assert response.status_code == 200, response.text
    body = response.json()
    comparison = body["comparison"]
    assert body["status"] == "COMPARED"
    assert comparison["visual_similarity_score"] == pytest.approx(100.0)
    assert comparison["score_is_calibrated"] is False
    assert comparison["same_person_assessment"]["label"] == "LIKELY_SAME_PERSON"
    assert comparison["same_person_assessment"]["calibrated"] is False
    assert comparison["identity_probability"] is None
    assert body["completed_stages"][-1] == "report"
    assert body["performance"]["processing_time_ms"] >= 0


def test_api_compare_rejects_pair_without_a_face(
    client: TestClient, gradient_image: np.ndarray
) -> None:
    import io

    buffer = io.BytesIO()
    Image.fromarray(gradient_image).save(buffer, format="PNG")
    payload = buffer.getvalue()
    response = client.post(
        "/api/v1/compare",
        files={
            "image1": ("first.png", payload, "image/png"),
            "image2": ("second.png", payload, "image/png"),
        },
    )
    assert response.status_code == 422, response.text
    assert response.json()["error"]["code"] == "FACE_NOT_FOUND"
