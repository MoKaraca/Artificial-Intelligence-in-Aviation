"""
Train the Gate 3 (`Spec Fig. 10`) Foreign Obstacle Pad Crop Classifier (`PadObstacleClassifier`).

Extracts all unclipped FCP (cls=2) and FAL (cls=3) pad crops from `configs/data_teknofest_spec.yaml`:
  - Pads overlapping any Vehicle/Human GT box in the same image -> labeled occupied (1.0)
  - Clean unoccupied pads -> labeled clean (0.0), paired with:
      * Hard-negative cast-shadow clean pads (`0.0`) so tree/building shadows never trigger FPs
      * 2x `synthesize_obstructed_pad()` synthetic foreign-obstacle copies (`1.0`)
  - Includes pseudo-thermal (`white-hot`/`black-hot`) and blur augmentations during training.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from aviation_ai.mission1.pad_classifier import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    PadObstacleClassifier,
    synthesize_cast_shadow_clean_pad,
    synthesize_obstructed_pad,
)
from eval_mission1 import IMAGE_EXTS, load_yolo_gt_boxes, resolve_split_dirs


def _circle_intersects_box(cx: float, cy: float, r: float, box: list[float]) -> bool:
    x1, y1, x2, y2 = box
    qx = min(max(cx, x1), x2)
    qy = min(max(cy, y1), y2)
    return (cx - qx) ** 2 + (cy - qy) ** 2 <= r * r


def extract_pad_samples(
    data_yaml: Path,
    split: str,
    seed: int = 42,
    max_images: int = 0,
) -> list[tuple[np.ndarray, float]]:
    img_dir, lbl_dir = resolve_split_dirs(data_yaml, split)
    img_paths = sorted(p for p in img_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
    if max_images > 0:
        img_paths = img_paths[:max_images]

    rng = np.random.default_rng(seed)
    samples: list[tuple[np.ndarray, float]] = []

    for img_path in img_paths:
        lbl_path = lbl_dir / f"{img_path.stem}.txt"
        if not lbl_path.is_file():
            continue
        raw = lbl_path.read_text(encoding="utf-8", errors="ignore")
        if not any(line.startswith(("2 ", "3 ")) for line in raw.splitlines()):
            continue

        img = cv2.imread(str(img_path))
        if img is None:
            continue
        h, w = img.shape[:2]
        gt_boxes = load_yolo_gt_boxes(lbl_path, width=w, height=h)
        obstacles = [g["box"] for g in gt_boxes if g["cls"] in (0, 1)]
        pads = [g["box"] for g in gt_boxes if g["cls"] in (2, 3)]

        for pb in pads:
            x1, y1, x2, y2 = pb
            if x1 <= 4 or y1 <= 4 or x2 >= (w - 4) or y2 >= (h - 4):
                continue
            bw, bh = x2 - x1, y2 - y1
            if bw < 18 or bh < 18:
                continue

            mx, my = bw * 0.10, bh * 0.10
            cx1 = max(0, int(round(x1 - mx)))
            cy1 = max(0, int(round(y1 - my)))
            cx2 = min(w, int(round(x2 + mx)))
            cy2 = min(h, int(round(y2 + my)))
            crop = img[cy1:cy2, cx1:cx2]
            if crop.size == 0:
                continue

            pcx, pcy = (x1 + x2) * 0.5, (y1 + y2) * 0.5
            pr = 0.5 * max(bw, bh) * 1.15
            occupied_by_gt = any(_circle_intersects_box(pcx, pcy, pr, ob) for ob in obstacles)

            if occupied_by_gt:
                samples.append((crop, 1.0))
            else:
                samples.append((crop, 0.0))
                samples.append((synthesize_cast_shadow_clean_pad(crop, rng=rng), 0.0))
                samples.append((synthesize_obstructed_pad(crop, rng=rng), 1.0))
                samples.append((synthesize_obstructed_pad(crop, rng=rng), 1.0))

    return samples


class PadCropDataset(Dataset):
    def __init__(self, samples: list[tuple[np.ndarray, float]], input_size: int = 224, augment: bool = False):
        self.samples = samples
        self.input_size = int(input_size)
        self.augment = bool(augment)
        self.rng = np.random.default_rng(123)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        crop_bgr, label = self.samples[idx]
        img = crop_bgr
        if self.augment:
            if self.rng.random() < 0.5:
                img = cv2.flip(img, 1)
            if self.rng.random() < 0.5:
                img = cv2.flip(img, 0)
            rot_k = int(self.rng.integers(0, 4))
            if rot_k > 0:
                img = np.rot90(img, rot_k).copy()
            # Pseudo-thermal grayscale / polarity flip (Spec §2.1)
            if self.rng.random() < 0.20:
                gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
                if self.rng.random() < 0.5:
                    gray = 255 - gray
                img = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
            # Motion / defocus blur (Spec Fig. 3)
            if self.rng.random() < 0.15:
                k = int(self.rng.choice([3, 5]))
                img = cv2.GaussianBlur(img, (k, k), sigmaX=float(self.rng.uniform(0.8, 1.8)))

        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, (self.input_size, self.input_size), interpolation=cv2.INTER_LINEAR)
        arr = (resized.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
        x = torch.from_numpy(arr.transpose(2, 0, 1))
        y = torch.tensor([label], dtype=torch.float32)
        return x, y


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Fig. 10 PadObstacleClassifier on extracted FCP/FAL crops.")
    parser.add_argument("--data", type=Path, default=ROOT / "configs" / "data_teknofest_spec.yaml")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--device", type=str, default="0")
    parser.add_argument("--pretrained", action="store_true", help="Initialize MobileNetV3-Small from ImageNet weights.")
    parser.add_argument("--out", type=Path, default=ROOT / "runs" / "pad_classifier" / "best_pad_classifier.pt")
    parser.add_argument("--max-images", type=int, default=0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    print(f"Extracting FCP/FAL crops from {args.data} ...", flush=True)
    train_samples = extract_pad_samples(args.data, "train", seed=42, max_images=args.max_images)
    val_samples = extract_pad_samples(args.data, "val", seed=99, max_images=args.max_images)
    print(f"Samples -> train: {len(train_samples)}, val: {len(val_samples)}", flush=True)
    if not train_samples or not val_samples:
        raise RuntimeError("No FCP/FAL pad samples found in dataset.")

    train_loader = DataLoader(PadCropDataset(train_samples, augment=True), batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(PadCropDataset(val_samples, augment=False), batch_size=args.batch_size, shuffle=False)

    clf = PadObstacleClassifier(pretrained=args.pretrained, device=args.device)
    optimizer = torch.optim.AdamW(clf.net.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.epochs))
    criterion = nn.BCEWithLogitsLoss()

    best_acc = -1.0
    history = []

    for epoch in range(1, args.epochs + 1):
        clf.net.train()
        train_loss = 0.0
        for xb, yb in train_loader:
            xb, yb = xb.to(clf.device), yb.to(clf.device)
            optimizer.zero_grad(set_to_none=True)
            logits = clf.net(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            train_loss += float(loss.item()) * len(xb)
        scheduler.step()

        clf.net.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(clf.device), yb.to(clf.device)
                probs = torch.sigmoid(clf.net(xb))
                preds = (probs >= 0.5).float()
                correct += int((preds == yb).sum().item())
                total += len(xb)

        val_acc = correct / max(1, total)
        avg_loss = train_loss / max(1, len(train_samples))
        history.append({"epoch": epoch, "train_loss": round(avg_loss, 4), "val_acc": round(val_acc, 4)})
        print(f"Epoch {epoch:02d}/{args.epochs} | train_loss={avg_loss:.4f} | val_acc={val_acc:.4f}", flush=True)

        if val_acc > best_acc:
            best_acc = val_acc
            clf.save(args.out)

    meta_path = args.out.with_suffix(".json")
    meta_path.write_text(
        json.dumps({"best_val_acc": best_acc, "train_samples": len(train_samples), "val_samples": len(val_samples), "history": history}, indent=2),
        encoding="utf-8",
    )
    print(f"Saved best PadObstacleClassifier (val_acc={best_acc:.4f}) -> {args.out}")


if __name__ == "__main__":
    main()
