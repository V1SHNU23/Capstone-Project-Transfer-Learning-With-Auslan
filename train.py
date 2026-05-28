"""
Fine-tune I3D on the Auslan subset dataset.

Usage
-----
python train.py [--weights PATH] [--freeze_until BLOCK] [--num_classes N]
                [--epochs N] [--lr LR] [--batch_size N]

Defaults
--------
  --freeze_until  Mixed_4f
  --num_classes   100
  --epochs        30
  --lr            0.0001
  --batch_size    4
"""

import argparse
import csv
import json
import os
import random
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from models.i3d import InceptionI3d

# ── Paths ─────────────────────────────────────────────────────────────────────
ROOT = Path(__file__).parent
DATA_DIR = ROOT / "data" / "subset"
METADATA_CSV = ROOT / "data" / "subset_metadata.csv"
CLASS_MAP_PATH = ROOT / "data" / "class_map.json"
CHECKPOINT_DIR = ROOT / "checkpoints"


# ── Dataset ───────────────────────────────────────────────────────────────────

def _load_frames(video_path: Path, num_frames: int) -> np.ndarray:
    """
    Uniformly sample *num_frames* frames from a video file.

    Returns a (num_frames, H, W, 3) uint8 array in RGB order.
    If the video has fewer frames than requested the last frame is repeated.
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {video_path}")

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        # Fallback: count frames manually
        frames_raw = []
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frames_raw.append(frame)
        cap.release()
        total = len(frames_raw)
        if total == 0:
            raise RuntimeError(f"No frames decoded from {video_path}")
        indices = np.linspace(0, total - 1, num_frames, dtype=int)
        sampled = [frames_raw[i] for i in indices]
    else:
        indices = np.linspace(0, total - 1, num_frames, dtype=int)
        sampled = []
        for idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ok, frame = cap.read()
            if not ok:
                # Re-use the previous valid frame if seek fails
                frame = sampled[-1] if sampled else np.zeros((224, 224, 3), dtype=np.uint8)
            sampled.append(frame)
        cap.release()

    # BGR → RGB, resize
    out = []
    for frame in sampled:
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame = cv2.resize(frame, (224, 224), interpolation=cv2.INTER_LINEAR)
        out.append(frame)

    return np.stack(out, axis=0)   # (T, H, W, 3)


class AuslanDataset(Dataset):
    """
    Parameters
    ----------
    split       : 'train', 'valid', or 'test'
    metadata_csv: path to subset_metadata.csv
    video_dir   : root folder that contains train/, valid/, test/ subfolders
    class_map   : dict mapping gloss string → integer index
    num_frames  : number of frames to sample from each video (default 64)
    """

    def __init__(
        self,
        split: str,
        metadata_csv: Path | str,
        video_dir: Path | str,
        class_map: dict[str, int],
        num_frames: int = 64,
    ):
        self.split = split
        self.video_dir = Path(video_dir) / split
        self.class_map = class_map
        self.num_frames = num_frames
        self.augment = split == "train"

        df = pd.read_csv(metadata_csv)
        df = df[df["split"] == split].reset_index(drop=True)
        # Only keep rows whose gloss is in the class map
        df = df[df["gloss"].isin(class_map)].reset_index(drop=True)

        self.filenames = df["filename"].tolist()
        self.labels = [class_map[g] for g in df["gloss"]]

        if len(self.filenames) == 0:
            raise RuntimeError(
                f"No samples found for split='{split}'. "
                "Check that subset_metadata.csv and the class map are consistent."
            )

    def __len__(self) -> int:
        return len(self.filenames)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        video_path = self.video_dir / self.filenames[idx]
        frames = _load_frames(video_path, self.num_frames)  # (T, H, W, 3) uint8

        # Random horizontal flip for training
        if self.augment and random.random() < 0.5:
            frames = frames[:, :, ::-1, :]   # flip W axis

        # (T, H, W, 3) → float32 → normalise to [-1, 1]
        frames = frames.astype(np.float32) / 127.5 - 1.0

        # (T, H, W, 3) → (3, T, H, W)
        tensor = torch.from_numpy(
            np.ascontiguousarray(frames.transpose(3, 0, 1, 2))
        )
        return tensor, self.labels[idx]


# ── Class-map helper ──────────────────────────────────────────────────────────

def build_class_map(metadata_csv: Path) -> dict[str, int]:
    """
    Build a gloss → index mapping sorted alphabetically.
    Saves the result to CLASS_MAP_PATH.
    """
    df = pd.read_csv(metadata_csv)
    classes = sorted(df["gloss"].unique().tolist())
    class_map = {gloss: idx for idx, gloss in enumerate(classes)}
    CLASS_MAP_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(CLASS_MAP_PATH, "w", encoding="utf-8") as f:
        json.dump(class_map, f, indent=2, ensure_ascii=False)
    print(f"Saved class map ({len(class_map)} classes) → {CLASS_MAP_PATH}")
    return class_map


# ── Training utilities ────────────────────────────────────────────────────────

def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimiser: torch.optim.Optimizer | None,
    device: torch.device,
    is_train: bool,
) -> tuple[float, float]:
    """Run one epoch; return (avg_loss, accuracy)."""
    model.train(is_train)
    total_loss = 0.0
    correct = 0
    total = 0

    with torch.set_grad_enabled(is_train):
        for clips, labels in tqdm(loader, desc="train" if is_train else "valid", leave=False):
            clips = clips.to(device)
            labels = labels.to(device)

            logits = model(clips)
            loss = criterion(logits, labels)

            if is_train:
                optimiser.zero_grad()
                loss.backward()
                optimiser.step()

            total_loss += loss.item() * labels.size(0)
            preds = logits.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

    avg_loss = total_loss / total
    accuracy = correct / total
    return avg_loss, accuracy


# ── Main ──────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune I3D on Auslan subset")
    parser.add_argument("--weights",       type=str,   default=None,
                        help="Path to pretrained .pt weights (optional)")
    parser.add_argument("--freeze_until",  type=str,   default="Mixed_4f",
                        help="Freeze all blocks up to and including this block name")
    parser.add_argument("--num_classes",   type=int,   default=100)
    parser.add_argument("--epochs",        type=int,   default=30)
    parser.add_argument("--lr",            type=float, default=1e-4)
    parser.add_argument("--batch_size",    type=int,   default=4)
    return parser.parse_args()


def main():
    args = parse_args()

    # ── Device ────────────────────────────────────────────────────────────────
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # ── Class map ─────────────────────────────────────────────────────────────
    class_map = build_class_map(METADATA_CSV)
    num_classes = args.num_classes
    if len(class_map) < num_classes:
        print(
            f"Warning: class map has {len(class_map)} classes "
            f"but --num_classes={num_classes}. Using {len(class_map)}."
        )
        num_classes = len(class_map)

    # ── Datasets & loaders ────────────────────────────────────────────────────
    train_ds = AuslanDataset("train", METADATA_CSV, DATA_DIR, class_map)
    valid_ds = AuslanDataset("valid", METADATA_CSV, DATA_DIR, class_map)

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=2,
        pin_memory=device.type == "cuda",
        drop_last=True,
    )
    valid_loader = DataLoader(
        valid_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=2,
        pin_memory=device.type == "cuda",
    )

    print(f"Train: {len(train_ds)} samples | Valid: {len(valid_ds)} samples")

    # ── Model ─────────────────────────────────────────────────────────────────
    model = InceptionI3d(num_classes=400)   # start with 400-class head

    if args.weights:
        print(f"Loading pretrained weights from: {args.weights}")
        model.load_pretrained(args.weights)

    # Swap classification head for the target number of classes
    model.replace_logits(num_classes)

    # Freeze lower layers
    if args.freeze_until:
        model.freeze_up_to(args.freeze_until)
        frozen_params = sum(p.numel() for p in model.parameters() if not p.requires_grad)
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(
            f"Frozen up to '{args.freeze_until}' — "
            f"frozen: {frozen_params:,}  trainable: {trainable_params:,}"
        )

    model = model.to(device)

    # ── Optimiser, loss, scheduler ────────────────────────────────────────────
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimiser = torch.optim.Adam(trainable, lr=args.lr, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    scheduler = torch.optim.lr_scheduler.StepLR(optimiser, step_size=10, gamma=0.1)

    # ── Checkpoints & log ─────────────────────────────────────────────────────
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    best_ckpt = CHECKPOINT_DIR / "best_model.pt"
    log_path = CHECKPOINT_DIR / "training_log.csv"

    log_fields = ["epoch", "train_loss", "train_acc", "val_loss", "val_acc"]
    with open(log_path, "w", newline="") as f:
        csv.DictWriter(f, fieldnames=log_fields).writeheader()

    best_val_acc = 0.0

    # ── Training loop ─────────────────────────────────────────────────────────
    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = run_epoch(
            model, train_loader, criterion, optimiser, device, is_train=True
        )
        val_loss, val_acc = run_epoch(
            model, valid_loader, criterion, None, device, is_train=False
        )
        scheduler.step()

        print(
            f"Epoch {epoch:>3}/{args.epochs}  "
            f"train_loss={train_loss:.4f}  train_acc={train_acc:.4f}  "
            f"val_loss={val_loss:.4f}  val_acc={val_acc:.4f}"
        )

        # Append to CSV log
        with open(log_path, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=log_fields)
            writer.writerow({
                "epoch": epoch,
                "train_loss": f"{train_loss:.6f}",
                "train_acc":  f"{train_acc:.6f}",
                "val_loss":   f"{val_loss:.6f}",
                "val_acc":    f"{val_acc:.6f}",
            })

        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimiser_state_dict": optimiser.state_dict(),
                    "val_acc": val_acc,
                    "val_loss": val_loss,
                    "num_classes": num_classes,
                    "class_map": class_map,
                },
                best_ckpt,
            )
            print(f"  ✓ New best val_acc={val_acc:.4f} — saved {best_ckpt}")

    print(f"\nTraining complete. Best val_acc={best_val_acc:.4f}")
    print(f"Best checkpoint : {best_ckpt}")
    print(f"Training log    : {log_path}")


if __name__ == "__main__":
    main()
