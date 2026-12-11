"""Response schemas — the JSON contract of the FaceCompare API."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class ErrorBody(BaseModel):
    code: str = Field(description="Stable machine-readable error code")
    message: str = Field(description="Human readable explanation")
    details: dict[str, Any] = Field(default_factory=dict)


class ErrorResponse(BaseModel):
    """Returned for every non-2xx response."""

    success: bool = False
    error: ErrorBody


class HealthResponse(BaseModel):
    status: str = "ok"
    service: str = "FaceCompare"
    version: str
    detection_available: bool = True
    uptime_s: float | None = None


class LimitInfo(BaseModel):
    max_upload_bytes: int
    max_dimension: int
    max_pixels: int
    max_decoded_mb: int
    supported_formats: list[str]
    accepted_extensions: list[str]


class MethodInfo(BaseModel):
    key: str
    name: str
    stage: str
    description: str


class InfoResponse(BaseModel):
    service: str
    version: str
    description: str
    methods: list[MethodInfo]
    limits: LimitInfo
    default_options: dict[str, Any]
    privacy: dict[str, Any]
    pipeline: list[str]


class CheckResult(BaseModel):
    check: str
    passed: bool
    detail: str


class ValidationReportModel(BaseModel):
    field: str
    filename: str
    valid: bool
    byte_size: int
    declared_extension: str
    detected_format: str | None = None
    width: int | None = None
    height: int | None = None
    megapixels: float | None = None
    exif_orientation: int = 1
    exif_orientation_applied: bool = False
    decoded_bytes: int | None = None
    checks: list[CheckResult] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    error: dict[str, Any] | None = None


class ValidateResponse(BaseModel):
    success: bool = True
    status: str = "VALID"
    image: ValidationReportModel
    performance: dict[str, Any] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)


class DetectResponse(BaseModel):
    """Face detection + image quality for one uploaded image (Phase 2).

    ``detection`` mirrors ``DetectionResult.to_dict()``: bounding box, size,
    relative position, method, reproducibility counters, quality report and
    explicitly ``null`` confidence probability.
    """

    success: bool = True
    status: str = "DETECTED"
    detection: dict[str, Any]
    performance: dict[str, Any] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)


class CompareResponse(BaseModel):
    """Uncalibrated visual comparison of one face from each uploaded image."""

    success: bool = True
    status: str = "COMPARED"
    comparison: dict[str, Any]
    completed_stages: list[str]
    performance: dict[str, Any] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)
