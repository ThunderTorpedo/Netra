"""Quick image quality check endpoint (POST /internal/ai/quality-check)."""

from __future__ import annotations

import logging

from fastapi import APIRouter, Request, UploadFile

from app.schemas.responses import (
    ExposureStatus,
    QualityCheckResponse,
    QualityResult,
    QualityStatus,
)
from app.utils.image_processing import decode_image_bytes

logger = logging.getLogger(__name__)
router = APIRouter()


@router.post(
    "/quality-check",
    response_model=QualityCheckResponse,
    summary="Quick image quality assessment",
    tags=["Inference"],
)
async def quality_check(request: Request, file: UploadFile) -> QualityCheckResponse:
    """Check sharpness and exposure on an uploaded fundus image."""
    try:
        raw_bytes = await file.read()
        logger.info("Quality check: filename=%s, size=%d bytes", file.filename, len(raw_bytes))

        image = decode_image_bytes(raw_bytes)
        pipeline = request.app.state.pipeline
        return pipeline.run_quality_check(image)

    except ValueError as e:
        logger.warning("Quality check failed (invalid image): %s", e)
        return QualityCheckResponse(
            status="error",
            quality=QualityResult(gradable=False, blur_score=0.0, exposure=ExposureStatus.NORMAL),
            quality_status=QualityStatus.RETAKE_REQUIRED,
            error_message=str(e),
        )

    except Exception as e:
        logger.exception("Unexpected error during quality check")
        return QualityCheckResponse(
            status="error",
            quality=QualityResult(gradable=False, blur_score=0.0, exposure=ExposureStatus.NORMAL),
            quality_status=QualityStatus.RETAKE_REQUIRED,
            error_message=f"Internal error: {type(e).__name__}",
        )
