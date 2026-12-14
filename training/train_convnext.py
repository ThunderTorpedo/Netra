"""Local fine-tuning script for ConvNeXt-Small / ConvNeXt-Base on APTOS 2019 (224x224)."""

import argparse
import json
import os
from pathlib import Path
import sys
import time

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import cv2
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, cohen_kappa_score
from sklearn.model_selection import train_test_split
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
import torchvision.models as models
import torchvision.transforms as T
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (
    ARCHIVE_CKPT_DIR,
    CONFIGS_DIR,
    DATA_DIR,
    PROD_WEIGHTS_DIR,
    apply_optical_restoration,
)


class InMemoryRetinaDataset(Dataset):
    def __init__(self, df: pd.DataFrame, image_cache: dict[str, np.ndarray], is_train: bool = True):
        self.df = df.reset_index(drop=True)
        self.image_cache = image_cache
        self.normalize = T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])

        if is_train:
            self.transform = T.Compose([
                T.ToPILImage(),
                T.RandomHorizontalFlip(p=0.5),
                T.RandomVerticalFlip(p=0.5),
                T.RandomRotation(degrees=180),
                T.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.1),
                T.ToTensor(),
            ])
        else:
            self.transform = T.Compose([T.ToPILImage(), T.ToTensor()])

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        row = self.df.iloc[idx]
        rgb = self.image_cache.get(row["id_code"])
        if rgb is None:
            rgb = np.zeros((224, 224, 3), dtype=np.uint8)
        return self.normalize(self.transform(rgb)), int(row["diagnosis"])


def build_convnext_model(model_name: str = "convnext_small", num_classes: int = 5) -> nn.Module:
    if model_name == "convnext_base":
        model = models.convnext_base(weights=models.ConvNeXt_Base_Weights.DEFAULT)
    else:
        model = models.convnext_small(weights=models.ConvNeXt_Small_Weights.DEFAULT)

    in_features = model.classifier[2].in_features
    model.classifier[2] = nn.Sequential(
        nn.Dropout(p=0.3),
        nn.Linear(in_features, num_classes),
    )
    return model


def train(args) -> None:
    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    print(f"Training on device: {device}")
    if device.type == "cuda":
        vram_gb = torch.cuda.get_device_properties(0).total_memory / 1024**3
        print(f"GPU: {torch.cuda.get_device_name(0)} ({vram_gb:.1f} GB VRAM)")

    csv_path = DATA_DIR / "train.csv"
    if not csv_path.exists():
        print(f"train.csv not found in {DATA_DIR}")
        return

    df = pd.read_csv(csv_path)
    img_files = list(DATA_DIR.glob("**/*.png")) + list(DATA_DIR.glob("**/*.jpg"))
    img_map = {f.stem: f for f in img_files}

    image_cache = {}
    t0_cache = time.time()
    for stem, fpath in tqdm(img_map.items(), desc="Loading scans"):
        bgr = cv2.imread(str(fpath))
        if bgr is None:
            continue
        if args.restore:
            bgr = apply_optical_restoration(bgr)
        image_cache[stem] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    print(f"Cached {len(image_cache)} images in {time.time() - t0_cache:.1f}s")

    train_df, val_df = train_test_split(df, test_size=0.15, random_state=42, stratify=df["diagnosis"])
    counts = np.bincount(train_df["diagnosis"].values, minlength=5)
    class_weights = len(train_df) / (5.0 * np.maximum(counts, 1).astype(float))
    class_weights = class_weights / class_weights.sum() * 5.0
    weight_tensor = torch.tensor(class_weights, device=device, dtype=torch.float32)

    train_loader = DataLoader(
        InMemoryRetinaDataset(train_df, image_cache, is_train=True),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
    )
    val_loader = DataLoader(
        InMemoryRetinaDataset(val_df, image_cache, is_train=False),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
    )

    model = build_convnext_model(model_name=args.model, num_classes=5).to(device)
    print(f"Initialized {args.model} ({sum(p.numel() for p in model.parameters()):,} parameters)")

    criterion = nn.CrossEntropyLoss(weight=weight_tensor, label_smoothing=0.05)
    backbone_params = [p for n, p in model.named_parameters() if "classifier" not in n]
    head_params = [p for n, p in model.named_parameters() if "classifier" in n]

    optimizer = torch.optim.AdamW([
        {"params": backbone_params, "lr": args.lr * 0.2},
        {"params": head_params, "lr": args.lr},
    ], weight_decay=1e-3)

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    ARCHIVE_CKPT_DIR.mkdir(parents=True, exist_ok=True)
    save_path = ARCHIVE_CKPT_DIR / f"hospital_{args.model}.pt"

    history = {"train_loss": [], "val_loss": [], "val_acc": [], "qwk": [], "lr": []}
    best_acc, best_qwk, best_epoch = 0.0, 0.0, 0

    print(f"\nTraining: model={args.model}, epochs={args.epochs}, batch={args.batch_size}, lr={args.lr}")
    print(f"{'Epoch':>6} | {'Train Loss':>11} | {'Val Loss':>9} | {'Val Acc':>8} | {'QWK':>8} | {'LR':>10} | {'Time':>7}")
    print("-" * 80)

    start_total = time.time()
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        running_loss = 0.0

        for imgs, lbls in train_loader:
            imgs = imgs.to(device, non_blocking=True)
            lbls = lbls.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                outputs = model(imgs)
                loss = criterion(outputs, lbls)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            running_loss += loss.item() * len(lbls)

        scheduler.step()
        train_loss = running_loss / len(train_df)

        model.eval()
        val_loss = 0.0
        val_preds, val_targets = [], []
        with torch.no_grad():
            for imgs, lbls in val_loader:
                imgs = imgs.to(device, non_blocking=True)
                lbls = lbls.to(device, non_blocking=True)
                with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                    outputs = model(imgs)
                    v_loss = criterion(outputs, lbls)
                val_loss += v_loss.item() * len(lbls)
                val_preds.extend(torch.argmax(outputs, dim=1).cpu().numpy())
                val_targets.extend(lbls.cpu().numpy())

        if device.type == "cuda":
            torch.cuda.empty_cache()

        val_loss /= len(val_df)
        val_acc = accuracy_score(val_targets, val_preds)
        val_qwk = cohen_kappa_score(val_targets, val_preds, weights="quadratic")
        current_lr = optimizer.param_groups[1]["lr"]
        elapsed = time.time() - t0

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        history["qwk"].append(val_qwk)
        history["lr"].append(current_lr)

        saved_msg = ""
        if val_acc > best_acc or (val_acc >= best_acc - 0.005 and val_qwk > best_qwk):
            best_acc = max(best_acc, val_acc)
            best_qwk = max(best_qwk, val_qwk)
            best_epoch = epoch

            checkpoint = {
                "architecture": args.model,
                "model_name": f"ConvNeXt-Tier1-Hospital-{args.model}",
                "input_size": (224, 224),
                "num_classes": 5,
                "epoch": epoch,
                "val_acc": val_acc,
                "qwk": val_qwk,
                "state_dict": model.state_dict(),
            }
            torch.save(checkpoint, save_path)
            if args.deploy:
                PROD_WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
                torch.save(checkpoint, PROD_WEIGHTS_DIR / "hospital_cnn.pt")
            saved_msg = " [best]"

        print(f"{epoch:6d} | {train_loss:11.4f} | {val_loss:9.4f} | {val_acc*100:7.2f}% | {val_qwk:8.4f} | {current_lr:.2e} | {elapsed:6.1f}s{saved_msg}")

    total_time = (time.time() - start_total) / 60
    print(f"\nFinished in {total_time:.1f} min. Best epoch: {best_epoch} (acc={best_acc*100:.2f}%, qwk={best_qwk:.4f})")
    print(f"Saved checkpoint to {save_path}")

    CONFIGS_DIR.mkdir(parents=True, exist_ok=True)
    history_file = CONFIGS_DIR / "convnext_training_history.json"
    with open(history_file, "w") as f:
        json.dump(history, f, indent=2)
    print(f"Saved history to {history_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Netra Tier 1 ConvNeXt model")
    parser.add_argument("--model", type=str, default="convnext_small", choices=["convnext_small", "convnext_base"])
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4, help="Head learning rate")
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--deploy", action="store_true", default=False, help="Also export best weights to ai_worker/model/weights/hospital_cnn.pt")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--no-restore", dest="restore", action="store_false", help="Skip optical restoration")
    args = parser.parse_args()

    train(args)
