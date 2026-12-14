"""Evaluation script for Tier 1 and Tier 2 DR classifiers on the APTOS split."""

import argparse
from pathlib import Path
import sys
import time

import cv2
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import train_test_split
import torch
from torch.utils.data import DataLoader, Dataset
import torchvision.transforms as T
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (
    DATA_DIR,
    TIER1_WEIGHTS,
    TIER2_WEIGHTS,
    apply_optical_restoration,
    load_tier1_model,
    load_tier2_model,
    resize_hw,
)

GRADE_LABELS = ["0 (No DR)", "1 (Mild)", "2 (Moderate)", "3 (Severe)", "4 (Proliferative)"]


class EvalDataset(Dataset):
    def __init__(self, df: pd.DataFrame, img_map: dict[str, Path], restore: bool = True, target_size: tuple[int, int] = (224, 224)):
        self.df = df.reset_index(drop=True)
        self.img_map = img_map
        self.restore = restore
        self.target_size = target_size
        self.normalize = T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        self.to_tensor = T.Compose([T.ToPILImage(), T.ToTensor()])

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        img_id = row["id_code"]
        label = int(row["diagnosis"])

        path = self.img_map.get(img_id)
        if path and path.exists():
            bgr = cv2.imread(str(path))
        else:
            bgr = np.zeros((*self.target_size, 3), dtype=np.uint8)

        if self.restore:
            bgr = apply_optical_restoration(bgr)

        if (bgr.shape[0], bgr.shape[1]) != self.target_size:
            bgr = resize_hw(bgr, self.target_size, interpolation=cv2.INTER_LANCZOS4)

        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        tensor = self.to_tensor(rgb)
        return self.normalize(tensor), label


def evaluate(args) -> None:
    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    print(f"Running evaluation on {device}")

    csv_path = DATA_DIR / "train.csv"
    if not csv_path.exists():
        print(f"train.csv not found in {DATA_DIR}")
        return

    df = pd.read_csv(csv_path)
    img_files = list(DATA_DIR.glob("**/*.png")) + list(DATA_DIR.glob("**/*.jpg"))
    img_map = {f.stem: f for f in img_files}

    _, eval_df = train_test_split(df, test_size=0.15, random_state=42, stratify=df["diagnosis"])
    print(f"Test split: {len(eval_df)} images")

    do_restore = args.restore if args.restore is not None else (args.tier == "hospital")
    print(f"Optical restoration: {'enabled' if do_restore else 'disabled'}")

    if args.tier == "hospital":
        model = load_tier1_model(TIER1_WEIGHTS, device)
    else:
        model = load_tier2_model(TIER2_WEIGHTS, device)

    target_size = getattr(model, "input_size", (224, 224))
    eval_dataset = EvalDataset(eval_df, img_map, restore=do_restore, target_size=target_size)
    eval_loader = DataLoader(eval_dataset, batch_size=args.batch_size, shuffle=False, num_workers=2)

    all_preds, all_targets = [], []
    t0 = time.time()
    with torch.no_grad():
        for imgs, lbls in tqdm(eval_loader, desc=f"Evaluating ({args.tier})"):
            imgs = imgs.to(device)
            logits = model(imgs)
            preds = torch.argmax(logits, dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_targets.extend(lbls.numpy())

    elapsed = time.time() - t0
    avg_latency = (elapsed / len(eval_df)) * 1000

    y_true = np.array(all_targets)
    y_pred = np.array(all_preds)

    acc = accuracy_score(y_true, y_pred)
    prec, rec, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    qwk = cohen_kappa_score(y_true, y_pred, weights="quadratic")

    y_true_binary = (y_true >= 2).astype(int)
    y_pred_binary = (y_pred >= 2).astype(int)
    tp = np.sum((y_true_binary == 1) & (y_pred_binary == 1))
    tn = np.sum((y_true_binary == 0) & (y_pred_binary == 0))
    fp = np.sum((y_true_binary == 0) & (y_pred_binary == 1))
    fn = np.sum((y_true_binary == 1) & (y_pred_binary == 0))

    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    binary_acc = (tp + tn) / len(y_true)

    tier_title = f"Tier 1 ({getattr(model, 'model_name', 'Hospital')})" if args.tier == "hospital" else "Tier 2 (Edge)"
    print(f"\nNETRA Evaluation Report - {tier_title}")
    print(f"Images: {len(eval_df)} | Input: {target_size} | Avg latency: {avg_latency:.1f} ms/scan")
    print(f"Accuracy: {acc * 100:.2f}% | Macro P/R/F1: {prec:.4f} / {rec:.4f} / {f1:.4f} | QWK: {qwk:.4f}")
    print(f"Binary (Grade >= 2): Acc {binary_acc * 100:.2f}% | Sens {sensitivity * 100:.2f}% (missed {fn}) | Spec {specificity * 100:.2f}% (FP {fp})")

    print("\nPer-grade breakdown:")
    print(f"{'Grade':<18} | {'Scans':<10} | {'Correct':<8} | {'Recall':<8}")
    print("-" * 52)
    for g in range(5):
        total_g = np.sum(y_true == g)
        correct_g = np.sum((y_true == g) & (y_pred == g))
        rec_g = (correct_g / total_g * 100) if total_g > 0 else 0.0
        print(f"{GRADE_LABELS[g]:<18} | {total_g:<10} | {correct_g:<8} | {rec_g:6.2f}%")

    print("\nConfusion Matrix (rows=actual, cols=predicted):")
    cm = confusion_matrix(y_true, y_pred)
    print(f"{'':16} " + " ".join([f"P{i}:" for i in range(5)]))
    for i in range(5):
        row_str = "  ".join([f"{cm[i, j]:4d}" for j in range(5)])
        print(f"Actual {GRADE_LABELS[i]:13}: {row_str}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate Netra DR Classifier")
    parser.add_argument("--tier", type=str, default="hospital", choices=["hospital", "edge"])
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--restore", dest="restore", action="store_true", default=None, help="Enable optical restoration")
    parser.add_argument("--no-restore", dest="restore", action="store_false", default=None, help="Disable optical restoration")
    args = parser.parse_args()

    evaluate(args)
