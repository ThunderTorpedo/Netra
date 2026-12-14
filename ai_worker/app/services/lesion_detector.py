"""Fundus lesion detection service (microaneurysms, haemorrhages, exudates)."""

from __future__ import annotations

import hashlib
import logging
import random
from dataclasses import dataclass

import numpy as np

from app.config import settings
from app.schemas.responses import LesionType

logger = logging.getLogger(__name__)


@dataclass
class DetectedLesion:
    lesion_type: LesionType
    bbox: list[float]  # [x, y, width, height] normalized 0-1
    confidence: float


class LesionDetector:
    """Falls back to deterministic mock boxes when detector.pt is not present."""

    MODEL_NAME = "DR-LesionDet"
    VERSION = "0.1.0-stub"

    LESION_CLASSES = [
        LesionType.MICROANEURYSM,
        LesionType.HAEMORRHAGE,
        LesionType.EXUDATE,
    ]

    def __init__(self) -> None:
        self.weights_path = settings.detector_weights
        self.stub_mode = True
        self.model = None

        if self.weights_path.exists():
            self._load_real_model()
        else:
            logger.warning(
                "Detector weights not found at '%s'; using stub mode.",
                self.weights_path,
            )

    @property
    def is_loaded(self) -> bool:
        return not self.stub_mode

    def _load_real_model(self) -> None:
        try:
            import torch

            self.model = torch.load(
                self.weights_path,
                map_location=torch.device("cpu"),
                weights_only=False,
            )
            if hasattr(self.model, "eval"):
                self.model.eval()

            self.stub_mode = False
            self.VERSION = "1.0.0"
            logger.info("Detector weights loaded from '%s'", self.weights_path)

        except Exception:
            logger.exception("Failed to load detector weights; falling back to stub mode")
            self.stub_mode = True

    def detect(self, image: np.ndarray) -> list[DetectedLesion]:
        if self.stub_mode:
            return self._stub_detect(image)
        return self._real_detect(image)

    def _real_detect(self, image: np.ndarray) -> list[DetectedLesion]:
        import torch
        from app.utils.image_processing import resize_for_model, bgr_to_rgb

        resized = resize_for_model(image)
        rgb = bgr_to_rgb(resized)
        tensor = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).float() / 255.0

        with torch.no_grad():
            _raw_output = self.model(tensor)

        # Output parsing must be implemented once a real detector architecture is plugged in.
        lesions: list[DetectedLesion] = []
        return lesions

    def _stub_detect(self, image: np.ndarray) -> list[DetectedLesion]:
        """Generate deterministic mock boxes in the central retinal region."""
        pixel_hash = hashlib.md5(image.tobytes()[:4096]).hexdigest()
        seed = int(pixel_hash[:8], 16)
        rng = random.Random(seed)

        num_lesions = rng.choices([0, 1, 2, 3, 4], weights=[10, 30, 30, 20, 10])[0]

        lesions: list[DetectedLesion] = []
        for _ in range(num_lesions):
            lesion_type = rng.choice(self.LESION_CLASSES)
            x = round(rng.uniform(0.2, 0.7), 2)
            y = round(rng.uniform(0.2, 0.7), 2)

            if lesion_type == LesionType.MICROANEURYSM:
                w = round(rng.uniform(0.02, 0.05), 2)
                h = round(rng.uniform(0.02, 0.05), 2)
            elif lesion_type == LesionType.HAEMORRHAGE:
                w = round(rng.uniform(0.05, 0.12), 2)
                h = round(rng.uniform(0.04, 0.10), 2)
            else:
                w = round(rng.uniform(0.03, 0.08), 2)
                h = round(rng.uniform(0.03, 0.08), 2)

            confidence = round(rng.uniform(0.60, 0.97), 2)

            lesions.append(DetectedLesion(
                lesion_type=lesion_type,
                bbox=[x, y, w, h],
                confidence=confidence,
            ))

        logger.debug("Stub detect generated %d lesions", len(lesions))
        return lesions
