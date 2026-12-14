"""Inspect PyTorch checkpoint structure and head weights."""

import argparse
from pathlib import Path
import sys
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import TIER1_WEIGHTS


def inspect(checkpoint_path: Path) -> None:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    print(f"Path: {checkpoint_path}")
    print(f"Type: {type(checkpoint).__name__}")

    if isinstance(checkpoint, dict):
        meta = {k: v for k, v in checkpoint.items() if k not in ("state_dict", "model_state_dict")}
        if meta:
            print("Metadata:", meta)

        if "model_state_dict" in checkpoint:
            state_dict = checkpoint["model_state_dict"]
        elif "state_dict" in checkpoint:
            state_dict = checkpoint["state_dict"]
        else:
            state_dict = checkpoint
    else:
        raise TypeError("Expected a dictionary checkpoint or state_dict.")

    print(f"Tensor count: {len(state_dict)}")
    for key, tensor in state_dict.items():
        if key.endswith("weight") and ("classifier" in key or "head" in key):
            w = tensor.float()
            print(f"Head weight [{key}]: shape={tuple(w.shape)}, mean={float(w.mean()):.5f}, std={float(w.std()):.5f}")
        elif key.endswith("bias") and ("classifier" in key or "head" in key):
            b = tensor.float()
            print(f"Head bias   [{key}]: shape={tuple(b.shape)}, values={[round(x, 4) for x in b.tolist()]}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Inspect a NETRA model checkpoint")
    parser.add_argument("--path", type=Path, default=TIER1_WEIGHTS, help="Path to .pt/.pth checkpoint")
    args = parser.parse_args()
    inspect(args.path)
