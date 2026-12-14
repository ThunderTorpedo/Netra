"""Pydantic response schemas defining the API contract for the AI worker."""

from __future__ import annotations

from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field


class ExposureStatus(str, Enum):
    NORMAL = "normal"
    OVEREXPOSED = "overexposed"
    UNDEREXPOSED = "underexposed"


class Recommendation(str, Enum):
    ROUTINE_ANNUAL_CHECK = "ROUTINE_ANNUAL_CHECK"
    URGENT_REFERRAL = "URGENT_REFERRAL"


class LesionType(str, Enum):
    MICROANEURYSM = "MICROANEURYSM"
    HAEMORRHAGE = "HAEMORRHAGE"
    EXUDATE = "EXUDATE"


class QualityStatus(str, Enum):
    GRADABLE = "GRADABLE"
    RETAKE_REQUIRED = "RETAKE_REQUIRED"


class DeploymentTier(str, Enum):
    HOSPITAL = "hospital"
    EDGE = "edge"
    AUTO = "auto"


class QualityResult(BaseModel):
    gradable: bool
    blur_score: float = Field(description="Laplacian variance (higher is sharper)")
    exposure: ExposureStatus


class ScreeningResult(BaseModel):
    ai_grade: int = Field(ge=0, le=4, description="APTOS DR grade 0-4")
    referable_probability: float = Field(
        ge=0.0, le=1.0,
        description="Combined probability for referable grades (2-4)",
    )
    tier_used: DeploymentTier = Field(
        default=DeploymentTier.HOSPITAL,
        description="Model tier used for the final prediction (hospital or edge)",
    )
    model_name: str = Field(
        default="Custom-Conv2D-Tier1-Hospital",
        description="Classification model name",
    )
    escalated: bool = Field(
        default=False,
        description="True if an edge scan was escalated to Tier 1 in auto mode",
    )
    tier2_grade: int | None = Field(
        default=None,
        description="Initial Tier 2 grade when escalated in auto mode",
    )
    tier2_referable_probability: float | None = Field(
        default=None,
        description="Initial Tier 2 referable probability when escalated in auto mode",
    )


class Lesion(BaseModel):
    type: LesionType
    bbox: list[float] = Field(
        min_length=4, max_length=4,
        description="[x, y, width, height] normalized to 0-1",
    )
    confidence: float = Field(ge=0.0, le=1.0)


class AnalyzeResponse(BaseModel):
    status: Literal["success", "error"]
    quality: QualityResult
    screening_result: ScreeningResult | None = Field(
        default=None,
        description="None when quality check fails (RETAKE_REQUIRED)",
    )
    recommendation: Recommendation | None = Field(
        default=None,
        description="None when quality check fails",
    )
    lesions: list[Lesion] = Field(default_factory=list)
    error_message: str | None = None


class QualityCheckResponse(BaseModel):
    status: Literal["success", "error"]
    quality: QualityResult
    quality_status: QualityStatus
    error_message: str | None = None


class HealthResponse(BaseModel):
    status: Literal["healthy", "unhealthy"]
    model_loaded: bool
    uptime_seconds: float


class ModelInfoResponse(BaseModel):
    classifier: str = Field(description="Classifier architecture name")
    classifier_version: str
    detector: str = Field(description="Detector architecture name")
    detector_version: str
    input_size: list[int] = Field(description="Expected [H, W] input dimensions")
    stub_mode: bool = Field(description="True if running in stub mode without loaded weights")
    active_tier: str = Field(default="hospital", description="Configured default deployment tier")
    tier1_hospital: dict = Field(
        default_factory=lambda: {
            "name": "ConvNeXt-Tier1-Hospital-28k-Balanced",
            "parameters": 87571589,
            "input_size": [256, 256],
            "accuracy_aptos": "84.18%",
            "qwk": 0.9065,
            "binary_sensitivity": "94.17%",
            "binary_specificity": "93.27%",
            "target": "Clinical Workstations & Central Hospitals",
        },
        description="Tier 1 Hospital Workstation model specifications",
    )
    tier2_edge: dict = Field(
        default_factory=lambda: {
            "name": "EfficientNet-B0",
            "parameters": 4010000,
            "accuracy_aptos": "83.20% - 85.30%",
            "cpu_latency": "< 250 ms",
            "target": "Point-of-Care & Rural Offline Screening",
        },
        description="Tier 2 Edge Point-of-Care model specifications",
    )

