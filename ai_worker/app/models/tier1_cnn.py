"""Tier 1 Hospital Workstation DR classification architectures and checkpoint loader."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


class Tier1HospitalCNN(nn.Module):
    """5-layer Conv2D network for 224x224 fundus images (~103.1M parameters)."""

    MODEL_NAME = "Custom-Conv2D-Tier1-Hospital"
    VERSION = "1.0.0"

    def __init__(self, num_classes: int = 5) -> None:
        super().__init__()

        self.conv1 = nn.Sequential(
            nn.Conv2d(3, 8, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(8),
            nn.ReLU(inplace=True),
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(8, 16, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        self.conv3 = nn.Sequential(
            nn.Conv2d(16, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )
        self.conv4 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        self.conv5 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
        )
        self.spatial_dropout = nn.Dropout2d(p=0.5)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 56 * 56, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.5),
            nn.Linear(256, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.4),
            nn.Linear(512, num_classes),
        )

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.conv4(x)
        x = self.conv5(x)
        return x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.forward_features(x)
        features = self.spatial_dropout(features)
        return self.classifier(features)

    def total_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def build_convnext_hospital_model(model_name: str = "convnext_small", num_classes: int = 5) -> nn.Module:
    import torchvision.models as models

    if "base" in model_name.lower():
        model = models.convnext_base(weights=None)
    else:
        model = models.convnext_small(weights=None)

    in_features = model.classifier[2].in_features
    model.classifier[2] = nn.Sequential(
        nn.Dropout(p=0.3),
        nn.Linear(in_features, num_classes),
    )
    model.total_parameters = lambda: sum(p.numel() for p in model.parameters() if p.requires_grad)
    return model


def build_tier1_hospital_model(
    weights_path: Optional[Path | str] = None,
    device: Optional[torch.device] = None,
    num_classes: int = 5,
) -> tuple[nn.Module, bool]:
    """Load Tier 1 weights (auto-detecting ConvNeXt vs. custom Conv2D checkpoints)."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    weights_loaded = False
    model: nn.Module = Tier1HospitalCNN(num_classes=num_classes)

    if weights_path:
        path = Path(weights_path)
        if path.exists():
            try:
                checkpoint = torch.load(path, map_location=device, weights_only=False)
                arch = None
                if isinstance(checkpoint, dict):
                    arch = checkpoint.get("architecture")
                    if "state_dict" in checkpoint:
                        state_dict = checkpoint["state_dict"]
                    elif "model_state_dict" in checkpoint:
                        state_dict = checkpoint["model_state_dict"]
                    else:
                        state_dict = checkpoint
                else:
                    state_dict = checkpoint

                is_convnext = (arch and "convnext" in str(arch)) or any(
                    "features." in k and "block" in k for k in state_dict.keys()
                )

                if is_convnext:
                    arch_name = arch if arch else "convnext_small"
                    model = build_convnext_hospital_model(model_name=arch_name, num_classes=num_classes)
                    model.load_state_dict(state_dict)
                    default_size = (384, 384) if "384" in str(arch_name) else (224, 224)
                    input_size = checkpoint.get("input_size", default_size) if isinstance(checkpoint, dict) else (224, 224)
                    model.input_size = tuple(input_size)
                    model.architecture = str(arch_name)
                    model.model_name = (
                        str(checkpoint.get("model_name"))
                        if isinstance(checkpoint, dict) and checkpoint.get("model_name")
                        else f"ConvNeXt-Tier1-Hospital-{arch_name}"
                    )
                    model.checkpoint_metrics = (
                        {
                            k: checkpoint[k]
                            for k in ("epoch", "val_acc", "qwk")
                            if k in checkpoint
                        }
                        if isinstance(checkpoint, dict)
                        else {}
                    )
                    weights_loaded = True
                    logger.info("Loaded Tier 1 ConvNeXt (%s, input_size=%s) from '%s'", arch_name, input_size, path)
                else:
                    model = Tier1HospitalCNN(num_classes=num_classes)
                    model.load_state_dict(state_dict)
                    model.input_size = (224, 224)
                    model.architecture = "custom_conv2d"
                    model.model_name = Tier1HospitalCNN.MODEL_NAME
                    model.checkpoint_metrics = {}
                    weights_loaded = True
                    logger.info("Loaded Tier 1 Custom Conv2D from '%s'", path)

            except Exception as e:
                logger.warning("Could not load Tier 1 weights from '%s' (%s); using untrained model.", path, e)
                model = Tier1HospitalCNN(num_classes=num_classes)

    model.to(device)
    model.eval()
    return model, weights_loaded
