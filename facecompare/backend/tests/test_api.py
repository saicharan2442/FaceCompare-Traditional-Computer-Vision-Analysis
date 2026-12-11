"""Phase 1 — API tests: health, info, validation endpoints and error envelopes."""

from __future__ import annotations

import io

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.config import get_settings
from app.main import app
from app.utils.security import count_temp_dirs


@pytest.fixture()
def client() -> TestClient:
    with TestClient(app) as test_client:
        yield test_client


def _upload(client: TestClient, data: bytes, filename: str, field: str = "image"):
    return client.post(
        "/api/v1/validate",
        files={field: (filename, data, "application/octet-stream")},
    )


# --- meta endpoints ---------------------------------------------------------
def test_health_returns_ok(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["service"] == "FaceCompare"
    assert body["version"]
    assert body["detection_available"] is True


def test_health_alias(client: TestClient) -> None:
    assert client.get("/api/v1/health").status_code == 200


def test_info_describes_limits_and_privacy(client: TestClient) -> None:
    body = client.get("/api/v1/info").json()
    assert body["service"] == "FaceCompare"
    assert body["limits"]["max_upload_bytes"] == 10 * 1024 * 1024
    assert set(body["limits"]["supported_formats"]) == {"JPEG", "PNG", "WEBP"}
    assert body["privacy"]["images_leave_machine"] is False
    assert body["privacy"]["neural_face_models"] is False
    keys = {m["key"] for m in body["methods"]}
    assert {"geometric", "lbp_texture", "orb_matching"} <= keys
    assert body["default_options"]["detector"] == "haar"
    assert body["pipeline"] == [
        "validate",
        "detect_faces",
        "normalize_face_regions",
        "compare_structure",
        "compare_color_distribution",
        "fuse_scores",
        "report",
    ]


def test_info_weights_are_non_negative(client: TestClient) -> None:
    options = client.get("/api/v1/info").json()["default_options"]
    assert all(v >= 0 for v in options["weights"].values())


# --- validation endpoint ----------------------------------------------------
def test_validate_accepts_png(client: TestClient, png_bytes: bytes) -> None:
    response = _upload(client, png_bytes, "face.png")
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["success"] is True
    assert body["status"] == "VALID"
    assert body["image"]["valid"] is True
    assert body["image"]["width"] == 320
    assert body["image"]["height"] == 240
    assert body["image"]["detected_format"] == "PNG"
    assert body["performance"]["processing_time_ms"] >= 0
    assert response.headers["x-process-time-ms"]


@pytest.mark.parametrize(
    ("filename", "payload_fixture", "status", "code"),
    [
        ("a.png", "gif_bytes", 415, "UNSUPPORTED_FORMAT"),
        ("a.txt", "png_bytes", 415, "UNSUPPORTED_FORMAT"),
        ("wide.png", "oversized_dimensions_png", 422, "IMAGE_TOO_LARGE"),
        ("huge.jpg", "oversized_payload_jpeg", 413, "PAYLOAD_TOO_LARGE"),
    ],
)
def test_validate_rejects_bad_uploads(
    client: TestClient, request: pytest.FixtureRequest, filename: str,
    payload_fixture: str, status: int, code: str
) -> None:
    payload = request.getfixturevalue(payload_fixture)
    response = _upload(client, payload, filename)
    assert response.status_code == status, response.text
    body = response.json()
    assert body["success"] is False
    assert body["error"]["code"] == code
    assert isinstance(body["error"]["message"], str) and body["error"]["message"]


def test_validate_rejects_empty_file(client: TestClient) -> None:
    response = _upload(client, b"", "empty.png")
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "EMPTY_UPLOAD"


def test_validate_rejects_corrupt_image(client: TestClient, truncated_png: bytes) -> None:
    response = _upload(client, truncated_png, "broken.png")
    assert response.status_code in (415, 422), response.text
    assert response.json()["success"] is False


def test_validate_missing_field_returns_structured_422(client: TestClient) -> None:
    response = client.post("/api/v1/validate", files={"other": ("a.png", b"x", "image/png")})
    assert response.status_code == 422
    body = response.json()
    assert body["success"] is False
    assert body["error"]["code"] == "INVALID_FIELD"
    assert body["error"]["details"]["issues"]


def test_validate_without_any_file(client: TestClient) -> None:
    response = client.post("/api/v1/validate")
    assert response.status_code in (400, 422)
    assert response.json()["success"] is False


def test_path_traversal_filename_is_neutralised(client: TestClient, png_bytes: bytes) -> None:
    response = _upload(client, png_bytes, "../../etc/passwd.png")
    assert response.status_code == 200
    assert response.json()["image"]["filename"] == "passwd.png"


def test_no_temp_files_remain_after_validation(
    client: TestClient, png_bytes: bytes, gif_bytes: bytes
) -> None:
    before = count_temp_dirs()
    _upload(client, png_bytes, "ok.png")
    _upload(client, gif_bytes, "bad.gif")
    assert count_temp_dirs() == before


def test_temp_files_are_created_and_removed_within_request(
    client: TestClient, png_bytes: bytes, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Validation never persists uploads: the report exists, the bytes do not."""
    response = _upload(client, png_bytes, "ok.png")
    assert response.status_code == 200
    # No path from the temp store leaks into the payload.
    assert "facecompare-" not in response.text
    assert count_temp_dirs() == 0
    del monkeypatch


def test_validation_is_deterministic(client: TestClient, png_bytes: bytes) -> None:
    first = _upload(client, png_bytes, "same.png").json()["image"]
    second = _upload(client, png_bytes, "same.png").json()["image"]
    assert first["width"] == second["width"]
    assert first["decoded_bytes"] == second["decoded_bytes"]
    assert first["byte_size"] == second["byte_size"]


def test_concurrent_validations_all_succeed(client: TestClient, png_bytes: bytes) -> None:
    import concurrent.futures

    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        futures = [
            pool.submit(_upload, client, png_bytes, f"img{i}.png") for i in range(6)
        ]
        results = [f.result() for f in futures]
    assert all(r.status_code == 200 for r in results)
    assert count_temp_dirs() == 0


def test_settings_cap_upload_bytes() -> None:
    assert get_settings().max_upload_bytes == 10 * 1024 * 1024


def test_png_bytes_fixture_is_valid_image(png_bytes: bytes) -> None:
    image = Image.open(io.BytesIO(png_bytes))
    assert image.format == "PNG"
    assert image.size == (320, 240)
