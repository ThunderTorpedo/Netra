"""Full DR screening inference endpoint (POST /internal/ai/analyze)."""

from __future__ import annotations

import logging

from fastapi import APIRouter, Query, Request, UploadFile

from app.schemas.responses import (
    AnalyzeResponse,
    DeploymentTier,
    ExposureStatus,
    QualityResult,
)
from app.utils.image_processing import decode_image_bytes

logger = logging.getLogger(__name__)
router = APIRouter()


@router.post(
    "/analyze",
    response_model=AnalyzeResponse,
    summary="Full DR screening inference pipeline",
    tags=["Inference"],
)
async def analyze(
    request: Request,
    file: UploadFile,
    tier: DeploymentTier = Query(
        default=DeploymentTier.HOSPITAL,
        description="Diagnostic tier: 'hospital' (Tier 1), 'edge' (Tier 2), or 'auto' (cascaded triage)",
    ),
    restore: bool | None = Query(
        default=None,
        description="Override optical restoration (CLAHE + unsharp masking). Defaults to app settings.",
    ),
) -> AnalyzeResponse:
    """Run image quality check, optional restoration, DR grading, and lesion detection."""
    try:
        raw_bytes = await file.read()
        logger.info(
            "Analyze request: filename=%s, size=%d bytes, tier=%s",
            file.filename, len(raw_bytes), tier.value,
        )

        image = decode_image_bytes(raw_bytes)
        pipeline = request.app.state.pipeline

        result = pipeline.run_full_analysis(image, tier=tier, enable_restoration=restore)

        logger.info(
            "Analyze complete: status=%s, recommendation=%s",
            result.status,
            result.recommendation.value if result.recommendation else "N/A (retake)",
        )
        return result

    except ValueError as e:
        logger.warning("Analyze failed (invalid image): %s", e)
        return AnalyzeResponse(
            status="error",
            quality=QualityResult(
                gradable=False, blur_score=0.0, exposure=ExposureStatus.NORMAL
            ),
            screening_result=None,
            recommendation=None,
            lesions=[],
            error_message=str(e),
        )

    except Exception as e:
        logger.exception("Unexpected error during analysis")
        return AnalyzeResponse(
            status="error",
            quality=QualityResult(
                gradable=False, blur_score=0.0, exposure=ExposureStatus.NORMAL
            ),
            screening_result=None,
            recommendation=None,
            lesions=[],
            error_message=f"Internal error: {type(e).__name__}",
        )
