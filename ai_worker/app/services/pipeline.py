"""Inference pipeline orchestrating IQA, optical restoration, classification, lesion detection, and referral verdict."""

from __future__ import annotations

import logging

import numpy as np

from app.config import settings
from app.schemas.responses import (
    AnalyzeResponse,
    DeploymentTier,
    Lesion,
    QualityCheckResponse,
    QualityStatus,
    Recommendation,
    ScreeningResult,
)
from app.services.classifier import DRClassifier
from app.services.lesion_detector import LesionDetector
from app.services.quality import QualityAssessor
from app.utils.image_processing import apply_optical_restoration

logger = logging.getLogger(__name__)


class InferencePipeline:
    def __init__(self) -> None:
        logger.info("Initializing inference pipeline...")

        self.quality_assessor = QualityAssessor()
        self.classifier = DRClassifier()
        self.detector = LesionDetector()
        self.referral_threshold = settings.referral_threshold

        logger.info(
            "Pipeline ready (classifier_stub=%s, detector_stub=%s, threshold=%.2f)",
            self.classifier.stub_mode,
            self.detector.stub_mode,
            self.referral_threshold,
        )

    @property
    def models_loaded(self) -> bool:
        return self.classifier.is_loaded

    def run_quality_check(self, image: np.ndarray) -> QualityCheckResponse:
        quality = self.quality_assessor.assess(image)

        return QualityCheckResponse(
            status="success",
            quality=quality,
            quality_status=(
                QualityStatus.GRADABLE
                if quality.gradable
                else QualityStatus.RETAKE_REQUIRED
            ),
        )

    def _get_recommendation(
        self,
        ai_grade: int,
        referable_probability: float,
    ) -> Recommendation:
        if ai_grade >= 2 or referable_probability >= self.referral_threshold:
            return Recommendation.URGENT_REFERRAL

        return Recommendation.ROUTINE_ANNUAL_CHECK

    def run_full_analysis(
        self,
        image: np.ndarray,
        tier: DeploymentTier = DeploymentTier.HOSPITAL,
        enable_restoration: bool | None = None,
    ) -> AnalyzeResponse:
        quality = self.quality_assessor.assess(image)

        if not quality.gradable:
            logger.info("IQA gate failed; returning RETAKE_REQUIRED")
            return AnalyzeResponse(
                status="success",
                quality=quality,
                screening_result=None,
                recommendation=None,
                lesions=[],
            )

        should_restore = (
            enable_restoration
            if enable_restoration is not None
            else settings.enable_optical_restoration
        )
        processed_image = apply_optical_restoration(image) if should_restore else image

        classification = self.classifier.predict(processed_image, tier=tier)
        logger.info(
            "Classification: tier=%s, model=%s, grade=%d, referable_prob=%.4f, escalated=%s",
            classification.tier_used.value,
            classification.model_name,
            classification.ai_grade,
            classification.referable_probability,
            classification.escalated,
        )

        screening_result = ScreeningResult(
            ai_grade=classification.ai_grade,
            referable_probability=round(classification.referable_probability, 2),
            tier_used=classification.tier_used,
            model_name=classification.model_name,
            escalated=classification.escalated,
            tier2_grade=classification.tier2_grade,
            tier2_referable_probability=(
                round(classification.tier2_referable_probability, 2)
                if classification.tier2_referable_probability is not None
                else None
            ),
        )

        raw_lesions = self.detector.detect(processed_image)
        lesions = [
            Lesion(
                type=detection.lesion_type,
                bbox=detection.bbox,
                confidence=round(detection.confidence, 2),
            )
            for detection in raw_lesions
        ]

        recommendation = self._get_recommendation(
            ai_grade=classification.ai_grade,
            referable_probability=classification.referable_probability,
        )

        logger.info(
            "Verdict: %s (grade=%d, probability=%.4f, threshold=%.2f, tier=%s)",
            recommendation.value,
            classification.ai_grade,
            classification.referable_probability,
            self.referral_threshold,
            classification.tier_used.value,
        )

        return AnalyzeResponse(
            status="success",
            quality=quality,
            screening_result=screening_result,
            recommendation=recommendation,
            lesions=lesions,
        )
