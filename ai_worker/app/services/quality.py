"""Image quality assessment (sharpness and exposure checks)."""

from __future__ import annotations

import logging

import cv2
import numpy as np

from app.config import settings
from app.schemas.responses import ExposureStatus, QualityResult
from app.utils.image_processing import to_grayscale

logger = logging.getLogger(__name__)


class QualityAssessor:
    def __init__(self) -> None:
        self.blur_threshold = settings.blur_threshold
        self.exposure_low = settings.exposure_low
        self.exposure_high = settings.exposure_high

    def assess(self, image: np.ndarray) -> QualityResult:
        """Run sharpness and exposure checks on a BGR image."""
        blur_score = self._compute_blur_score(image)
        exposure = self._compute_exposure(image)

        is_sharp = blur_score >= self.blur_threshold
        is_well_exposed = exposure == ExposureStatus.NORMAL
        gradable = is_sharp and is_well_exposed

        logger.info(
            "IQA result: blur_score=%.1f (threshold=%.1f), exposure=%s, gradable=%s",
            blur_score, self.blur_threshold, exposure.value, gradable,
        )

        return QualityResult(
            gradable=gradable,
            blur_score=round(blur_score, 1),
            exposure=exposure,
        )

    def _compute_blur_score(self, image: np.ndarray) -> float:
        gray = to_grayscale(image)
        laplacian = cv2.Laplacian(gray, cv2.CV_64F)
        return float(laplacian.var())

    def _compute_exposure(self, image: np.ndarray) -> ExposureStatus:
        """Measure mean pixel intensity inside the fundus region, ignoring black border padding."""
        gray = to_grayscale(image)
        mask = gray > 15
        mean_intensity = float(np.mean(gray[mask])) if np.any(mask) else float(np.mean(gray))

        if mean_intensity < self.exposure_low:
            return ExposureStatus.UNDEREXPOSED
        if mean_intensity > self.exposure_high:
            return ExposureStatus.OVEREXPOSED
        return ExposureStatus.NORMAL
