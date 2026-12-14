"""Standalone CLI runner for Tier 1 (hospital) and Tier 2 (edge) DR inference."""

import argparse
from pathlib import Path
import sys

import cv2
import numpy as np
import torch
import torchvision.transforms as T

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (
    CLASS_NAMES,
    TIER1_WEIGHTS,
    TIER2_WEIGHTS,
    apply_optical_restoration,
    load_tier1_model,
    load_tier2_model,
    resize_hw,
)


def predict(image_path: str, tier: str = "hospital", restore: bool = True, weights: str | None = None) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    img_bgr = cv2.imread(image_path)
    if img_bgr is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")

    if restore:
        img_bgr = apply_optical_restoration(img_bgr)

    if tier.lower() == "hospital":
        model = load_tier1_model(Path(weights) if weights else TIER1_WEIGHTS, device)
        tier_label = f"Tier 1 ({getattr(model, 'model_name', 'Hospital')})"
    else:
        model = load_tier2_model(Path(weights) if weights else TIER2_WEIGHTS, device)
        tier_label = "Tier 2 (Edge EfficientNet-B0)"

    target_size = getattr(model, "input_size", (224, 224))
    resized = resize_hw(img_bgr, target_size)
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    transform = T.Compose([
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    tensor = transform(rgb).unsqueeze(0).to(device)

    with torch.no_grad():
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1)[0].tolist()

    grade = int(np.argmax(probs))
    referable_prob = sum(probs[2:])
    verdict = "URGENT_REFERRAL" if grade >= 2 or referable_prob >= 0.4 else "ROUTINE_ANNUAL_CHECK"

    print(f"\nNETRA Inference - {tier_label}")
    print(f"Image:                 {image_path}")
    print(f"Input Size:            {target_size}")
    print(f"Predicted Grade:       {grade} ({CLASS_NAMES[grade]})")
    print(f"Referable Probability: {referable_prob:.4f}")
    print(f"Verdict:               {verdict}")
    print("Class Probabilities:")
    for name, p in zip(CLASS_NAMES, probs):
        print(f"  {name:18s}: {p * 100:6.2f}%")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Netra Dual-Tier DR Inference")
    parser.add_argument("--image", type=str, required=True, help="Path to fundus scan image")
    parser.add_argument("--tier", type=str, default="hospital", choices=["hospital", "edge"], help="Deployment tier")
    parser.add_argument("--weights", type=str, default=None, help="Optional override path to model weights")
    parser.add_argument("--restore", dest="restore", action="store_true", default=None, help="Enable optical restoration")
    parser.add_argument("--no-restore", dest="restore", action="store_false", default=None, help="Disable optical restoration")
    args = parser.parse_args()

    do_restore = args.restore if args.restore is not None else (args.tier == "hospital")
    predict(args.image, tier=args.tier, restore=do_restore, weights=args.weights)
