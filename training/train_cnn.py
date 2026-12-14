"""Training script for the legacy Tier 1 5-layer Conv2D model with in-VRAM caching and focal loss."""

import argparse
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, cohen_kappa_score
from sklearn.model_selection import train_test_split
import torch
import torch.nn as nn
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (
    ARCHIVE_CKPT_DIR,
    CONFIGS_DIR,
    DATA_DIR,
    PROD_WEIGHTS_DIR,
    Tier1HospitalCNN,
    apply_optical_restoration,
)

# Class-proportional multipliers used to balance 3,662 scans into ~28k samples
AUGMENTATION_FACTORS = {0: 3, 1: 15, 2: 6, 3: 30, 4: 16}


class ClassBalancedFocalLoss(nn.Module):
    def __init__(self, alpha: torch.Tensor | None = None, gamma: float = 2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce_loss = nn.functional.cross_entropy(inputs, targets, reduction="none")
        pt = torch.exp(-ce_loss)
        loss = ((1.0 - pt) ** self.gamma) * ce_loss
        if self.alpha is not None:
            loss = self.alpha[targets] * loss
        return loss.mean()


class GPUBatchAugmentor:
    def __init__(self, device: torch.device):
        self.device = device
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    def augment_and_normalize(self, x_uint8: torch.Tensor, is_train: bool = True) -> torch.Tensor:
        x = x_uint8.float().div_(255.0)
        if is_train:
            batch_size = x.shape[0]
            h_flip = torch.rand(batch_size, 1, 1, 1, device=self.device) < 0.5
            x = torch.where(h_flip, torch.flip(x, dims=[3]), x)

            v_flip = torch.rand(batch_size, 1, 1, 1, device=self.device) < 0.5
            x = torch.where(v_flip, torch.flip(x, dims=[2]), x)

            rot_k = torch.randint(0, 4, (batch_size,), device=self.device)
            for k in range(1, 4):
                mask = rot_k == k
                if mask.any():
                    x[mask] = torch.rot90(x[mask], k=k, dims=[2, 3])

            bright = 1.0 + (torch.rand(batch_size, 1, 1, 1, device=self.device) - 0.5) * 0.15
            x = torch.clamp(x * bright, 0.0, 1.0)

        return (x - self.mean) / self.std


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
    train_raw, val_df = train_test_split(df, test_size=0.15, random_state=42, stratify=df["diagnosis"])

    dfs = []
    for grade, mult in AUGMENTATION_FACTORS.items():
        subset = train_raw[train_raw["diagnosis"] == grade]
        dfs.append(pd.concat([subset] * mult, ignore_index=True))
    train_df = pd.concat(dfs, ignore_index=True).sample(frac=1.0, random_state=42).reset_index(drop=True)

    print(f"Train samples: {len(train_df):,} (expanded from {len(train_raw):,}) | Val: {len(val_df):,}")

    img_files = list(DATA_DIR.glob("**/*.png")) + list(DATA_DIR.glob("**/*.jpg"))
    img_map = {f.stem: f for f in img_files}
    unique_ids = df["id_code"].unique().tolist()
    id_to_idx = {img_id: i for i, img_id in enumerate(unique_ids)}

    total_imgs = len(unique_ids)
    all_imgs_tensor = torch.zeros((total_imgs, 3, 224, 224), dtype=torch.uint8, device=device)

    t0_cache = time.time()
    for img_id, idx in tqdm(id_to_idx.items(), desc="Caching scans"):
        fpath = img_map.get(img_id)
        if fpath and fpath.exists():
            bgr = cv2.imread(str(fpath))
            if args.restore:
                bgr = apply_optical_restoration(bgr)
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            all_imgs_tensor[idx] = torch.from_numpy(rgb).permute(2, 0, 1)

    print(f"Cached {total_imgs} images in {time.time() - t0_cache:.1f}s")

    train_indices = torch.tensor([id_to_idx[uid] for uid in train_df["id_code"]], device=device, dtype=torch.long)
    train_labels = torch.tensor(train_df["diagnosis"].values, device=device, dtype=torch.long)
    val_indices = torch.tensor([id_to_idx[uid] for uid in val_df["id_code"]], device=device, dtype=torch.long)
    val_labels = torch.tensor(val_df["diagnosis"].values, device=device, dtype=torch.long)

    model = Tier1HospitalCNN(num_classes=5).to(device)
    print(f"Initialized Tier1HospitalCNN ({sum(p.numel() for p in model.parameters()):,} parameters)")

    ARCHIVE_CKPT_DIR.mkdir(parents=True, exist_ok=True)
    save_path = ARCHIVE_CKPT_DIR / "hospital_cnn_legacy.pt"

    if args.resume and save_path.exists():
        ckpt = torch.load(save_path, map_location=device, weights_only=False)
        state_dict = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
        if isinstance(state_dict, dict) and any(k.startswith("conv1.") for k in state_dict):
            model.load_state_dict(state_dict)
            print(f"Resumed legacy CNN weights from {save_path}")
        else:
            print(f"Skipping resume: {save_path} is not a Tier1HospitalCNN checkpoint.")

    counts = np.bincount(train_df["diagnosis"].values, minlength=5)
    class_weights = len(train_df) / (5.0 * np.maximum(counts, 1).astype(float))
    class_weights = class_weights / class_weights.sum() * 5.0
    alpha_tensor = torch.tensor(class_weights, device=device, dtype=torch.float32)

    criterion = (
        ClassBalancedFocalLoss(alpha=alpha_tensor, gamma=args.gamma)
        if args.loss == "focal"
        else nn.CrossEntropyLoss(label_smoothing=0.1)
    )

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
    augmentor = GPUBatchAugmentor(device=device)

    history = {"train_loss": [], "val_loss": [], "val_acc": [], "qwk": [], "lr": []}
    best_acc, best_qwk, best_epoch = 0.0, 0.0, 0
    patience_counter = 0

    batch_size = args.batch_size
    num_train, num_val = len(train_indices), len(val_indices)

    print(f"\nTraining: epochs={args.epochs}, batch={batch_size}, lr={args.lr}, loss={args.loss}, patience={args.patience}")
    print(f"{'Epoch':>6} | {'Train Loss':>11} | {'Val Loss':>9} | {'Val Acc':>8} | {'QWK':>8} | {'LR':>10} | {'Time':>7}")
    print("-" * 80)

    start_total = time.time()
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        running_loss = 0.0

        perm = torch.randperm(num_train, device=device)
        epoch_indices = train_indices[perm]
        epoch_labels = train_labels[perm]

        for i in range(0, num_train, batch_size):
            b_idx = epoch_indices[i : i + batch_size]
            b_lbl = epoch_labels[i : i + batch_size]
            b_imgs_norm = augmentor.augment_and_normalize(all_imgs_tensor[b_idx], is_train=True)

            optimizer.zero_grad(set_to_none=True)
            outputs = model(b_imgs_norm)
            loss = criterion(outputs, b_lbl)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            running_loss += loss.item() * len(b_lbl)

        scheduler.step()
        train_loss = running_loss / num_train

        model.eval()
        val_loss = 0.0
        val_preds, val_targets = [], []
        with torch.no_grad():
            for i in range(0, num_val, batch_size):
                b_idx = val_indices[i : i + batch_size]
                b_lbl = val_labels[i : i + batch_size]
                b_imgs_norm = augmentor.augment_and_normalize(all_imgs_tensor[b_idx], is_train=False)

                outputs = model(b_imgs_norm)
                v_loss = criterion(outputs, b_lbl)
                val_loss += v_loss.item() * len(b_lbl)
                val_preds.extend(torch.argmax(outputs, dim=1).cpu().numpy())
                val_targets.extend(b_lbl.cpu().numpy())

        val_loss /= num_val
        val_acc = accuracy_score(val_targets, val_preds)
        val_qwk = cohen_kappa_score(val_targets, val_preds, weights="quadratic")
        current_lr = optimizer.param_groups[0]["lr"]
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
            patience_counter = 0

            torch.save(model.state_dict(), save_path)
            if args.deploy:
                PROD_WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
                torch.save(model.state_dict(), PROD_WEIGHTS_DIR / "hospital_cnn.pt")
            saved_msg = " [best]"
        else:
            patience_counter += 1
            if patience_counter >= args.patience:
                print(f"Early stopping at epoch {epoch}")
                break

        print(f"{epoch:6d} | {train_loss:11.4f} | {val_loss:9.4f} | {val_acc*100:7.2f}% | {val_qwk:8.4f} | {current_lr:.2e} | {elapsed:6.1f}s{saved_msg}")

    total_time = (time.time() - start_total) / 60
    print(f"\nFinished in {total_time:.1f} min. Best epoch: {best_epoch} (acc={best_acc*100:.2f}%, qwk={best_qwk:.4f})")
    print(f"Saved weights to {save_path}")

    CONFIGS_DIR.mkdir(parents=True, exist_ok=True)
    history_file = CONFIGS_DIR / "training_history.json"
    with open(history_file, "w") as f:
        json.dump(history, f, indent=2)
    print(f"Saved history to {history_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train legacy Tier 1 custom CNN")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--loss", type=str, default="focal", choices=["focal", "ce"])
    parser.add_argument("--gamma", type=float, default=2.0)
    parser.add_argument("--resume", action="store_true", default=False)
    parser.add_argument("--deploy", action="store_true", default=False, help="Also export best weights to ai_worker/model/weights/hospital_cnn.pt")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--no-restore", dest="restore", action="store_false", help="Skip optical restoration")
    args = parser.parse_args()

    train(args)
