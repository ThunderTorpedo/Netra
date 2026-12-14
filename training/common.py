"""Shared model definitions, preprocessing, and checkpoint utilities for ml/src."""

from __future__ import annotations

import os
from pathlib import Path
import urllib.request
import cv2
import numpy as np
import torch
import torch.nn as nn
import torchvision.models as models
from torchvision.models import efficientnet_b0

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent
TRAINING_ROOT = Path(__file__).resolve().parent
DATA_DIR = TRAINING_ROOT / "data" / "aptos_224"
CONFIGS_DIR = TRAINING_ROOT / "configs"
ARCHIVE_CKPT_DIR = TRAINING_ROOT / "checkpoints"
PROD_WEIGHTS_DIR = WORKSPACE_ROOT / "ai_worker" / "model" / "weights"

TIER1_WEIGHTS = PROD_WEIGHTS_DIR / "hospital_cnn.pt"
TIER2_WEIGHTS = PROD_WEIGHTS_DIR / "classifier.pt"

CLASS_NAMES = [
    "No DR",
    "Mild NPDR",
    "Moderate NPDR",
    "Severe NPDR",
    "Proliferative DR",
]


class Tier1HospitalCNN(nn.Module):
    """Legacy 5-layer Conv2D baseline architecture (~103.1M parameters)."""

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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.conv4(x)
        x = self.conv5(x)
        x = self.spatial_dropout(x)
        return self.classifier(x)


def apply_optical_restoration(image_bgr: np.ndarray) -> np.ndarray:
    """Apply L-channel CLAHE in CIE L*a*b* space followed by unsharp masking."""
    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l_enh = clahe.apply(l)
    enhanced = cv2.cvtColor(cv2.merge((l_enh, a, b)), cv2.COLOR_LAB2BGR)
    gaussian = cv2.GaussianBlur(enhanced, (0, 0), sigmaX=3.0)
    restored = cv2.addWeighted(enhanced, 1.3, gaussian, -0.3, 0)
    return np.clip(restored, 0, 255).astype(np.uint8)


def resize_hw(image: np.ndarray, size_hw: tuple[int, int], interpolation: int = cv2.INTER_LINEAR) -> np.ndarray:
    """Resize an image using (height, width) semantics."""
    return cv2.resize(image, (size_hw[1], size_hw[0]), interpolation=interpolation)


DEFAULT_RELEASE_BASE_URL = os.environ.get(
    "WEIGHTS_RELEASE_BASE_URL",
    "https://github.com/ThunderTorpedo/Netra/releases/download/v1.0.0",
)


def ensure_weight_file(path: Path, base_url: str = DEFAULT_RELEASE_BASE_URL) -> Path:
    """Download a missing weight file from GitHub Releases if not present locally."""
    if path.exists():
        return path

    url = f"{base_url.rstrip('/')}/{path.name}"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    print(f"Weights not found locally. Downloading {path.name} from {url}...")
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "netra-cli"})
        with urllib.request.urlopen(req, timeout=60) as resp, tmp_path.open("wb") as out:
            while True:
                chunk = resp.read(1024 * 1024)
                if not chunk:
                    break
                out.write(chunk)
        tmp_path.replace(path)
        return path
    except Exception as exc:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise FileNotFoundError(
            f"Weights not found at {path} and auto-download failed ({exc}). "
            f"Download them from {url} into {path.parent}."
        ) from exc


def load_tier1_model(weights_path: Path | None, device: torch.device) -> nn.Module:
    """Load Tier 1 weights (auto-detecting ConvNeXt vs. legacy Conv2D checkpoints)."""
    path = ensure_weight_file(weights_path or TIER1_WEIGHTS)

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
        if "base" in str(arch_name).lower():
            model = models.convnext_base(weights=None)
        else:
            model = models.convnext_small(weights=None)
        model.classifier[2] = nn.Sequential(
            nn.Dropout(p=0.3),
            nn.Linear(model.classifier[2].in_features, 5),
        )
        model.load_state_dict(state_dict)
        default_size = (384, 384) if "384" in str(arch_name) else (224, 224)
        model.input_size = tuple(checkpoint.get("input_size", default_size)) if isinstance(checkpoint, dict) else (224, 224)
        model.model_name = (
            checkpoint.get("model_name", f"ConvNeXt-{arch_name}")
            if isinstance(checkpoint, dict)
            else f"ConvNeXt-{arch_name}"
        )
    else:
        model = Tier1HospitalCNN(num_classes=5)
        model.load_state_dict(state_dict)
        model.input_size = (224, 224)
        model.model_name = "Custom-Conv2D-Tier1-Hospital"

    model.to(device)
    model.eval()
    return model


def load_tier2_model(weights_path: Path | None, device: torch.device) -> nn.Module:
    path = ensure_weight_file(weights_path or TIER2_WEIGHTS)

    model = efficientnet_b0(weights=None)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, 5)
    state_dict = torch.load(path, map_location=device, weights_only=True)
    model.load_state_dict(state_dict)
    model.input_size = (224, 224)
    model.model_name = "EfficientNet-B0"
    model.to(device)
    model.eval()
    return model
