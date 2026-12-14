"""Dual-tier Diabetic Retinopathy classifier (hospital workstation & edge tiers)."""

from __future__ import annotations

import hashlib
import logging
import random
from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
from torchvision.models import efficientnet_b0
import torchvision.transforms as T

from app.config import settings
from app.models.tier1_cnn import Tier1HospitalCNN, build_tier1_hospital_model
from app.schemas.responses import DeploymentTier
from app.utils.image_processing import (
    bgr_to_rgb,
    resize_for_model,
)
from app.utils.weights import ensure_weight_file

logger = logging.getLogger(__name__)


@dataclass
class ClassificationOutput:
    ai_grade: int
    referable_probability: float
    class_probabilities: list[float]
    tier_used: DeploymentTier = DeploymentTier.HOSPITAL
    model_name: str = "Custom-Conv2D-Tier1-Hospital"
    confidence: float = 0.0
    escalated: bool = False
    tier2_grade: Optional[int] = None
    tier2_referable_probability: Optional[float] = None


class DRClassifier:
    """Manages Tier 1 (hospital) and Tier 2 (edge) 5-class DR models."""

    TIER1_NAME = "Custom-Conv2D-Tier1-Hospital"
    TIER2_NAME = "EfficientNet-B0"
    VERSION = "2.0.0"

    def __init__(self) -> None:
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tier1_weights_path = settings.tier1_weights
        self.tier2_weights_path = settings.tier2_weights

        self.tier1_model: Optional[Tier1HospitalCNN] = None
        self.tier1_stub_mode = True

        self.tier2_model: Optional[nn.Module] = None
        self.tier2_stub_mode = True

        self.transform = T.Compose([
            T.ToTensor(),
            T.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ])

        self._load_tier1_model()
        self._load_tier2_model()

    @property
    def is_loaded(self) -> bool:
        return not (self.tier1_stub_mode and self.tier2_stub_mode)

    @property
    def stub_mode(self) -> bool:
        if settings.default_tier == "hospital":
            return self.tier1_stub_mode
        return self.tier2_stub_mode

    @property
    def tier1_name(self) -> str:
        if not self.tier1_stub_mode and self.tier1_model is not None:
            return str(getattr(self.tier1_model, "model_name", self.TIER1_NAME))
        return self.TIER1_NAME

    @property
    def active_input_size(self) -> tuple[int, int]:
        if settings.default_tier == "hospital" and self.tier1_model is not None and not self.tier1_stub_mode:
            return tuple(getattr(self.tier1_model, "input_size", (224, 224)))
        return (224, 224)

    @property
    def MODEL_NAME(self) -> str:
        return self.tier1_name if settings.default_tier == "hospital" else self.TIER2_NAME

    def _load_tier1_model(self) -> None:
        try:
            ensure_weight_file(
                self.tier1_weights_path,
                base_url=settings.weights_release_base_url,
                enabled=settings.auto_download_weights,
            )
            model, loaded = build_tier1_hospital_model(
                weights_path=self.tier1_weights_path,
                device=self.device,
                num_classes=5,
            )
            self.tier1_model = model
            self.tier1_stub_mode = not loaded

            if loaded:
                logger.info("Tier 1 weights loaded from '%s'", self.tier1_weights_path)
            else:
                logger.warning(
                    "Tier 1 weights not found at '%s'; using stub mode.",
                    self.tier1_weights_path,
                )
        except Exception:
            logger.exception("Failed to load Tier 1 model")
            self.tier1_model = None
            self.tier1_stub_mode = True

    def _load_tier2_model(self) -> None:
        try:
            ensure_weight_file(
                self.tier2_weights_path,
                base_url=settings.weights_release_base_url,
                enabled=settings.auto_download_weights,
            )
            if self.tier2_weights_path.exists():
                model = efficientnet_b0(weights=None)
                model.classifier[1] = nn.Linear(model.classifier[1].in_features, 5)

                state_dict = torch.load(
                    self.tier2_weights_path,
                    map_location=self.device,
                    weights_only=True,
                )
                model.load_state_dict(state_dict)
                model.to(self.device)
                model.eval()

                self.tier2_model = model
                self.tier2_stub_mode = False
                logger.info("Tier 2 EfficientNet-B0 loaded from '%s' on %s", self.tier2_weights_path, self.device)
            else:
                logger.warning(
                    "Tier 2 weights not found at '%s'; using stub mode.",
                    self.tier2_weights_path,
                )
                self.tier2_model = None
                self.tier2_stub_mode = True
        except Exception:
            logger.exception("Failed to load Tier 2 weights")
            self.tier2_model = None
            self.tier2_stub_mode = True

    def _preprocess_tensor(self, image_bgr: np.ndarray, target_size: tuple[int, int] = (224, 224)) -> torch.Tensor:
        resized = resize_for_model(image_bgr, size=target_size)
        rgb = bgr_to_rgb(resized)
        return self.transform(rgb).unsqueeze(0).to(self.device)

    def predict_hospital(self, image_bgr: np.ndarray) -> ClassificationOutput:
        if self.tier1_stub_mode or self.tier1_model is None:
            return self._stub_predict(image_bgr, tier=DeploymentTier.HOSPITAL)

        target_size = getattr(self.tier1_model, "input_size", (224, 224))
        tensor = self._preprocess_tensor(image_bgr, target_size=target_size)
        with torch.no_grad():
            logits = self.tier1_model(tensor)
            probabilities = torch.softmax(logits, dim=1)[0]

        class_probs = [float(p.item()) for p in probabilities]
        ai_grade = int(torch.argmax(probabilities).item())
        referable_prob = float(sum(class_probs[2:]))
        confidence = float(max(class_probs))

        return ClassificationOutput(
            ai_grade=ai_grade,
            referable_probability=round(referable_prob, 4),
            class_probabilities=[round(p, 4) for p in class_probs],
            tier_used=DeploymentTier.HOSPITAL,
            model_name=self.tier1_name,
            confidence=round(confidence, 4),
        )

    def predict_edge(self, image_bgr: np.ndarray) -> ClassificationOutput:
        if self.tier2_stub_mode or self.tier2_model is None:
            return self._stub_predict(image_bgr, tier=DeploymentTier.EDGE)

        tensor = self._preprocess_tensor(image_bgr)
        with torch.no_grad():
            logits = self.tier2_model(tensor)
            probabilities = torch.softmax(logits, dim=1)[0]

        class_probs = [float(p.item()) for p in probabilities]
        ai_grade = int(torch.argmax(probabilities).item())
        referable_prob = float(sum(class_probs[2:]))
        confidence = float(max(class_probs))

        return ClassificationOutput(
            ai_grade=ai_grade,
            referable_probability=round(referable_prob, 4),
            class_probabilities=[round(p, 4) for p in class_probs],
            tier_used=DeploymentTier.EDGE,
            model_name=self.TIER2_NAME,
            confidence=round(confidence, 4),
        )

    def predict(
        self,
        image_bgr: np.ndarray,
        tier: DeploymentTier = DeploymentTier.HOSPITAL,
    ) -> ClassificationOutput:
        if tier == DeploymentTier.HOSPITAL:
            return self.predict_hospital(image_bgr)

        if tier == DeploymentTier.EDGE:
            return self.predict_edge(image_bgr)

        # Auto triage: screen with Tier 2 first, escalate referable or uncertain cases
        edge_out = self.predict_edge(image_bgr)
        should_escalate = (
            edge_out.ai_grade >= 2
            or edge_out.confidence < settings.escalation_confidence_threshold
        )

        if should_escalate:
            logger.info(
                "Auto triage: escalating to Tier 1 (edge_grade=%d, edge_conf=%.2f, edge_ref_prob=%.2f)",
                edge_out.ai_grade,
                edge_out.confidence,
                edge_out.referable_probability,
            )
            hospital_out = self.predict_hospital(image_bgr)
            hospital_out.escalated = True
            hospital_out.tier2_grade = edge_out.ai_grade
            hospital_out.tier2_referable_probability = edge_out.referable_probability
            return hospital_out

        return edge_out

    def _stub_predict(
        self,
        image_bgr: np.ndarray,
        tier: DeploymentTier,
    ) -> ClassificationOutput:
        """Deterministic fallback output seeded from image bytes when weights are absent."""
        pixel_hash = hashlib.md5(image_bgr.tobytes()[:4096]).hexdigest()
        seed = int(pixel_hash[:8], 16) % 100

        if seed < 48:
            grade = 0
        elif seed < 58:
            grade = 1
        elif seed < 85:
            grade = 2
        elif seed < 91:
            grade = 3
        else:
            grade = 4

        rng = random.Random(seed)
        raw = [rng.random() * 0.1 for _ in range(5)]

        if tier == DeploymentTier.HOSPITAL:
            raw[grade] += 4.5
            model_name = self.TIER1_NAME
        else:
            raw[grade] += 2.5
            model_name = self.TIER2_NAME

        total = sum(raw)
        class_probs = [round(v / total, 4) for v in raw]
        referable_prob = round(sum(class_probs[2:]), 4)
        confidence = max(class_probs)

        return ClassificationOutput(
            ai_grade=grade,
            referable_probability=referable_prob,
            class_probabilities=class_probs,
            tier_used=tier,
            model_name=model_name,
            confidence=round(confidence, 4),
        )
