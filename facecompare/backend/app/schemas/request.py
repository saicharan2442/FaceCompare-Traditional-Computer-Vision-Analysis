"""Request schemas.

Phase 1 ships the comparison option block because it is part of the public
contract advertised by ``GET /api/v1/info``; Phase 6 binds it to
``POST /api/v1/compare``.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field, field_validator

#: Engineering defaults only — explicitly NOT scientifically validated weights
#: (they are replaced by calibrated values in Phase 5 if a labelled dataset is
#: supplied).
DEFAULT_WEIGHTS: dict[str, float] = {
    "geometric": 0.30,
    "lbp_texture": 0.25,
    "orb_matching": 0.20,
    "structural_similarity": 0.15,
    "edge_similarity": 0.10,
}

DEFAULT_THRESHOLDS: dict[str, float] = {
    "high": 75.0,
    "moderate": 50.0,
}


class ComparisonOptions(BaseModel):
    """User-tunable comparison parameters (all optional)."""

    model_config = {"extra": "forbid"}

    detector: str = Field(default="haar", description="haar | lbp cascade detector")
    weights: dict[str, float] = Field(
        default_factory=lambda: dict(DEFAULT_WEIGHTS),
        description="Non-negative method weights; normalised before use.",
    )
    thresholds: dict[str, float] = Field(
        default_factory=lambda: dict(DEFAULT_THRESHOLDS),
        description="Classification thresholds on the 0-100 composite score.",
    )
    align: bool = Field(default=True, description="Align faces before comparison.")
    compute_orb: bool = Field(default=True)
    compute_lbp: bool = Field(default=True)

    @field_validator("detector")
    @classmethod
    def _valid_detector(cls, value: str) -> str:
        allowed = {"haar", "lbp"}
        lowered = value.strip().lower()
        if lowered not in allowed:
            raise ValueError(f"detector must be one of {sorted(allowed)}")
        return lowered

    @field_validator("weights")
    @classmethod
    def _valid_weights(cls, value: dict[str, float]) -> dict[str, float]:
        if not value:
            raise ValueError("weights must not be empty")
        for key, weight in value.items():
            if weight < 0:
                raise ValueError(f"weight '{key}' must be non-negative")
        return value

    @field_validator("thresholds")
    @classmethod
    def _valid_thresholds(cls, value: dict[str, float]) -> dict[str, float]:
        for key in ("high", "moderate"):
            if key in value and not (0.0 <= value[key] <= 100.0):
                raise ValueError(f"threshold '{key}' must be within 0..100")
        if "high" in value and "moderate" in value:
            if value["high"] < value["moderate"]:
                raise ValueError("threshold 'high' must be >= 'moderate'")
        return value

    def normalised_weights(self) -> dict[str, float]:
        """Weights scaled so they sum to 1.0 (zeros are dropped)."""
        total = sum(w for w in self.weights.values() if w > 0)
        if total <= 0:
            n = len(self.weights)
            return {k: 1.0 / n for k in self.weights} if n else {}
        return {k: (v / total) for k, v in self.weights.items() if v > 0}

    def as_dict(self) -> dict[str, Any]:
        return self.model_dump()
