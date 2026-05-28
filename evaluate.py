"""
Evaluate a trained I3D model on the test split.

Usage
-----
python evaluate.py --weights checkpoints/best_model.pt
                   [--experiment Exp1]
                   [--num_classes 100]
                   [--batch_size 4]
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import precision_recall_fscore_support
from torch.utils.data import DataLoader
from tqdm import tqdm

from models.i3d import InceptionI3d
from train import AuslanDataset

# ── Paths ─────────────────────────────────────────────────────────────────────
ROOT           = Path(__file__).parent
DATA_DIR       = ROOT / "data" / "subset"
METADATA_CSV   = ROOT / "data" / "subset_metadata.csv"
CLASS_MAP_PATH = ROOT / "data" / "class_map.json"
CHECKPOINT_DIR = ROOT / "checkpoints"
EVAL_CSV       = CHECKPOINT_DIR / "eval_results.csv"

EVAL_CSV_FIELDS = ["experiment", "weights_path", "top1_acc", "precision", "recall", "f1"]


# ── Helpers ───────────────────────────────────────────────────────────────────

def load_class_map(path: Path) -> dict[str, int]:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def load_model(weights_path: str, num_classes: int, device: torch.device) -> torch.nn.Module:
    model = InceptionI3d(num_classes=400)
    print(f"Loading weights from: {weights_path}")
    model.load_pretrained(weights_path)
    model.replace_logits(num_classes)

    # If the checkpoint was saved by train.py it wraps the state dict
    state = torch.load(weights_path, map_location="cpu")
    if isinstance(state, dict) and "model_state_dict" in state:
        model.load_state_dict(state["model_state_dict"])
        print(
            f"Loaded full model state from train.py checkpoint "
            f"(epoch {state.get('epoch', '?')}, "
            f"val_acc={state.get('val_acc', '?'):.4f})"
        )

    model = model.to(device)
    model.eval()
    return model


def run_inference(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> tuple[list[int], list[int]]:
    """Return (all_preds, all_labels) for the full loader."""
    all_preds: list[int] = []
    all_labels: list[int] = []

    with torch.no_grad():
        for clips, labels in tqdm(loader, desc="evaluating", leave=True):
            clips  = clips.to(device)
            logits = model(clips)
            preds  = logits.argmax(dim=1).cpu().tolist()
            all_preds.extend(preds)
            all_labels.extend(labels.tolist())

    return all_preds, all_labels


def compute_metrics(
    preds: list[int], labels: list[int]
) -> tuple[float, float, float, float]:
    """Return (top1_acc, macro_precision, macro_recall, macro_f1)."""
    correct  = sum(p == l for p, l in zip(preds, labels))
    top1_acc = correct / len(labels)

    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, preds, average="macro", zero_division=0
    )
    return top1_acc, float(precision), float(recall), float(f1)


def append_eval_csv(row: dict) -> None:
    """Append one result row to EVAL_CSV, writing a header if the file is new."""
    EVAL_CSV.parent.mkdir(parents=True, exist_ok=True)
    write_header = not EVAL_CSV.exists()
    with open(EVAL_CSV, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=EVAL_CSV_FIELDS)
        if write_header:
            writer.writeheader()
        writer.writerow(row)


# ── CLI ───────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate I3D on the Auslan test split")
    parser.add_argument("--weights",    type=str, required=True,
                        help="Path to the .pt checkpoint produced by train.py")
    parser.add_argument("--experiment", type=str, default="default",
                        help="Experiment label written to eval_results.csv (e.g. 'Exp1')")
    parser.add_argument("--num_classes", type=int, default=100)
    parser.add_argument("--batch_size",  type=int, default=4)
    return parser.parse_args()


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    args = parse_args()

    # ── Device ────────────────────────────────────────────────────────────────
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # ── Class map ─────────────────────────────────────────────────────────────
    if not CLASS_MAP_PATH.exists():
        raise FileNotFoundError(
            f"Class map not found at {CLASS_MAP_PATH}. "
            "Run train.py at least once to generate it."
        )
    class_map = load_class_map(CLASS_MAP_PATH)
    num_classes = args.num_classes
    if len(class_map) < num_classes:
        print(
            f"Warning: class map has {len(class_map)} classes "
            f"but --num_classes={num_classes}. Using {len(class_map)}."
        )
        num_classes = len(class_map)
    print(f"Class map loaded: {num_classes} classes")

    # ── Dataset & loader (mirrors train.py exactly) ───────────────────────────
    test_ds = AuslanDataset("test", METADATA_CSV, DATA_DIR, class_map)
    test_loader = DataLoader(
        test_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=2,
        pin_memory=device.type == "cuda",
    )
    print(f"Test samples: {len(test_ds)}")

    # ── Model ─────────────────────────────────────────────────────────────────
    model = load_model(args.weights, num_classes, device)

    # ── Inference ─────────────────────────────────────────────────────────────
    preds, labels = run_inference(model, test_loader, device)

    # ── Metrics ───────────────────────────────────────────────────────────────
    top1_acc, precision, recall, f1 = compute_metrics(preds, labels)

    print("\n" + "=" * 50)
    print("EVALUATION RESULTS")
    print("=" * 50)
    print(f"  Experiment  : {args.experiment}")
    print(f"  Weights     : {args.weights}")
    print(f"  Top-1 Acc   : {top1_acc:.4f}  ({top1_acc * 100:.2f}%)")
    print(f"  Precision   : {precision:.4f}  (macro)")
    print(f"  Recall      : {recall:.4f}  (macro)")
    print(f"  F1-score    : {f1:.4f}  (macro)")
    print("=" * 50)

    # ── Save to CSV ───────────────────────────────────────────────────────────
    row = {
        "experiment":  args.experiment,
        "weights_path": args.weights,
        "top1_acc":    f"{top1_acc:.6f}",
        "precision":   f"{precision:.6f}",
        "recall":      f"{recall:.6f}",
        "f1":          f"{f1:.6f}",
    }
    append_eval_csv(row)
    print(f"\nResults appended to {EVAL_CSV}")


if __name__ == "__main__":
    main()
