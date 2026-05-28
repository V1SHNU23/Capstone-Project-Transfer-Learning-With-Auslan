"""
Publication-quality figures for the Auslan I3D capstone report.

Generates:
  figures/fig1_loss_curves.png
  figures/fig2_accuracy_curves.png
  figures/fig3_metrics_comparison.png
  figures/fig4_confusion_matrix.png
  figures/fig5_per_class_f1.png
  figures/per_class_metrics_exp2.csv
  figures/top5_accuracy.csv

Usage
-----
python generate_figures.py
"""

import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    confusion_matrix,
    precision_recall_fscore_support,
)
from torch.utils.data import DataLoader
from tqdm import tqdm

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

from models.i3d import InceptionI3d
from train import AuslanDataset

# --- Paths ---------------------------------------------------------------------
CKPT_DIR     = ROOT / "checkpoints"
DATA_DIR     = ROOT / "data" / "subset"
METADATA_CSV = ROOT / "data" / "subset_metadata.csv"
CLASS_MAP    = ROOT / "data" / "class_map.json"
FIGURES_DIR  = ROOT / "figures"

TRAINING_LOGS = {
    "Exp1": CKPT_DIR / "experiment1_frozen_Mixed4f_30epochs.csv",
    "Exp2": CKPT_DIR / "experiment2_frozen_Mixed3c_50epochs.csv",
    "Exp3": CKPT_DIR / "experiment3_fullfinetune_50epochs.csv",
    "Exp4": CKPT_DIR / "experiment4_baseline_30epochs.csv",
}
CHECKPOINTS = {
    "Exp1": CKPT_DIR / "experiment1_best_model.pt",
    "Exp2": CKPT_DIR / "experiment2_best_model.pt",
    "Exp3": CKPT_DIR / "experiment3_best_model.pt",
    "Exp4": CKPT_DIR / "experiment4_best_model.pt",
}
EVAL_RESULTS = CKPT_DIR / "eval_results.csv"

# Subplot titles for Figures 1 & 2
EXP_TITLES = {
    "Exp1": "Exp 1: WLASL Pretrained, Frozen up to Mixed_4f\n30 epochs",
    "Exp2": "Exp 2: WLASL Pretrained, Frozen up to Mixed_3c\n50 epochs",
    "Exp3": "Exp 3: WLASL Pretrained, Full Fine-tune\n50 epochs",
    "Exp4": "Exp 4: Random Initialisation, Full Fine-tune\n30 epochs",
}

# Consistent per-experiment colour palette
EXP_COLORS = {
    "Exp1": "#4472C4",   # steel blue
    "Exp2": "#70AD47",   # medium green
    "Exp3": "#ED7D31",   # orange
    "Exp4": "#C00000",   # dark red
}

# --- Global matplotlib style --------------------------------------------------
plt.rcParams.update({
    "figure.facecolor":  "white",
    "axes.facecolor":    "white",
    "axes.edgecolor":    "#444444",
    "axes.linewidth":    0.8,
    "axes.spines.top":   False,
    "axes.spines.right": False,
    "grid.color":        "#E0E0E0",
    "grid.linewidth":    0.6,
    "font.family":       "DejaVu Sans",
    "font.size":         10,
    "axes.titlesize":    11,
    "axes.labelsize":    10,
    "xtick.labelsize":   9,
    "ytick.labelsize":   9,
    "legend.fontsize":   9,
    "legend.framealpha": 0.85,
    "lines.linewidth":   1.8,
})

DPI = 300


# --- Helpers ------------------------------------------------------------------

def load_class_map() -> dict[str, int]:
    with open(CLASS_MAP, encoding="utf-8") as f:
        return json.load(f)


def load_model(ckpt_path: Path, device: torch.device) -> InceptionI3d:
    """Load a fine-tuned I3D checkpoint produced by train.py."""
    state = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    num_classes = state.get("num_classes", 100)
    model = InceptionI3d(num_classes=400)
    model.replace_logits(num_classes)
    model.load_state_dict(state["model_state_dict"])
    model.to(device)
    model.eval()
    return model


def make_test_loader(class_map: dict[str, int], batch_size: int = 4) -> DataLoader:
    """Build the test DataLoader with the same settings as evaluate.py."""
    ds = AuslanDataset("test", METADATA_CSV, DATA_DIR, class_map)
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=2,
        pin_memory=True,
    )


def run_inference(
    model: InceptionI3d,
    loader: DataLoader,
    device: torch.device,
    desc: str = "inference",
) -> tuple[list[int], list[int], np.ndarray]:
    """
    Full-pass inference.

    Returns
    -------
    preds   : list[int]  predicted class indices
    labels  : list[int]  ground-truth class indices
    logits  : (N, C) float32 numpy array -- raw class scores for top-k
    """
    all_preds:  list[int]  = []
    all_labels: list[int]  = []
    logit_chunks: list[np.ndarray] = []

    with torch.no_grad():
        for clips, lbls in tqdm(loader, desc=desc, leave=True):
            clips  = clips.to(device)
            out    = model(clips)                    # (B, C)
            preds  = out.argmax(dim=1).cpu().tolist()
            all_preds.extend(preds)
            all_labels.extend(lbls.tolist())
            logit_chunks.append(out.cpu().numpy())

    all_logits = np.vstack(logit_chunks)             # (N, C)
    return all_preds, all_labels, all_logits


def top_k_accuracy(logits: np.ndarray, labels: list[int], k: int = 5) -> float:
    top_k = np.argsort(logits, axis=1)[:, -k:] # (N, k) -- k highest scores
    correct = sum(labels[i] in top_k[i] for i in range(len(labels)))
    return correct / len(labels)


# --- Figure 1: Loss curves ----------------------------------------------------

def fig1_loss_curves() -> None:
    print("Generating Figure 1: loss curvesâ€¦")
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(
        "Training and Validation Loss: All Experiments",
        fontsize=14, fontweight="bold", y=1.01,
    )

    for ax, (exp, csv_path) in zip(axes.flat, TRAINING_LOGS.items()):
        df    = pd.read_csv(csv_path)
        color = EXP_COLORS[exp]
        ax.plot(df["epoch"], df["train_loss"], color=color,
                linestyle="-",  label="Train loss")
        ax.plot(df["epoch"], df["val_loss"],   color=color,
                linestyle="--", label="Val loss",  alpha=0.8)
        ax.set_title(EXP_TITLES[exp], fontweight="bold")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Cross-entropy loss")
        ax.yaxis.grid(True)
        ax.set_xlim(left=1)
        ax.legend()

    plt.tight_layout()
    out = FIGURES_DIR / "fig1_loss_curves.png"
    fig.savefig(str(out), dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved -> {out}")


# --- Figure 2: Accuracy curves ------------------------------------------------

def fig2_accuracy_curves() -> None:
    print("Generating Figure 2: accuracy curvesâ€¦")
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(
        "Training and Validation Accuracy: All Experiments",
        fontsize=14, fontweight="bold", y=1.01,
    )

    for ax, (exp, csv_path) in zip(axes.flat, TRAINING_LOGS.items()):
        df    = pd.read_csv(csv_path)
        color = EXP_COLORS[exp]
        ax.plot(df["epoch"], df["train_acc"], color=color,
                linestyle="-",  label="Train acc")
        ax.plot(df["epoch"], df["val_acc"],   color=color,
                linestyle="--", label="Val acc",  alpha=0.8)
        # Mark best val_acc
        best_idx = df["val_acc"].idxmax()
        ax.axvline(df.loc[best_idx, "epoch"], color=color,
                   linestyle=":", linewidth=1.2, alpha=0.6)
        ax.annotate(
            f"Best val={df.loc[best_idx,'val_acc']:.3f}",
            xy=(df.loc[best_idx, "epoch"], df.loc[best_idx, "val_acc"]),
            xytext=(5, -15), textcoords="offset points",
            fontsize=7.5, color=color,
        )
        ax.set_title(EXP_TITLES[exp], fontweight="bold")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Accuracy")
        ax.yaxis.grid(True)
        ax.set_xlim(left=1)
        ax.set_ylim(bottom=0)
        ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1, decimals=0))
        ax.legend()

    plt.tight_layout()
    out = FIGURES_DIR / "fig2_accuracy_curves.png"
    fig.savefig(str(out), dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved -> {out}")


# --- Figure 3: Test metrics comparison ------------------------------------------

def fig3_metrics_comparison() -> None:
    print("Generating Figure 3: test metrics comparisonâ€¦")

    df = pd.read_csv(EVAL_RESULTS)
    # De-duplicate: keep first occurrence of each experiment
    df = df.drop_duplicates(subset=["experiment"], keep="first").reset_index(drop=True)

    # Ensure Exp1â€“Exp4 ordering
    exp_order = ["Exp1", "Exp2", "Exp3", "Exp4"]
    df["experiment"] = pd.Categorical(df["experiment"], categories=exp_order, ordered=True)
    df = df.sort_values("experiment").reset_index(drop=True)

    metrics      = ["top1_acc", "precision", "recall", "f1"]
    metric_labels = ["Top-1 Accuracy", "Precision (macro)", "Recall (macro)", "F1 (macro)"]
    metric_colors = ["#4472C4", "#70AD47", "#ED7D31", "#C00000"]

    n_exp     = len(df)
    n_metrics = len(metrics)
    bar_w     = 0.18
    x         = np.arange(n_exp)

    fig, ax = plt.subplots(figsize=(12, 7))

    for m_idx, (metric, label, color) in enumerate(
        zip(metrics, metric_labels, metric_colors)
    ):
        offsets = (m_idx - (n_metrics - 1) / 2) * bar_w
        vals    = df[metric].values.astype(float)
        bars    = ax.bar(
            x + offsets, vals, bar_w,
            label=label, color=color, edgecolor="white", linewidth=0.5,
        )
        # Value labels above each bar
        for bar, v in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.008,
                f"{v:.3f}",
                ha="center", va="bottom", fontsize=7.5, color="#222222",
            )

    exp_labels = [
        "Exp 1\n(WLASL, Frz Mixed_4f\n30 ep.)",
        "Exp 2\n(WLASL, Frz Mixed_3c\n50 ep.)",
        "Exp 3\n(WLASL, Full FT\n50 ep.)",
        "Exp 4\n(No Pretrain\n30 ep.)",
    ]
    ax.set_xticks(x)
    ax.set_xticklabels(exp_labels, fontsize=9)
    ax.set_ylabel("Metric value", fontsize=11)
    ax.set_title(
        "Test-set Performance: All Experiments",
        fontsize=13, fontweight="bold",
    )
    ax.set_ylim(0, 0.72)
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1, decimals=0))
    ax.yaxis.grid(True, alpha=0.6)
    ax.legend(loc="upper left", fontsize=9)

    plt.tight_layout()
    out = FIGURES_DIR / "fig3_metrics_comparison.png"
    fig.savefig(str(out), dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved -> {out}")


# --- Figure 4: Confusion matrix -----------------------------------------------

def fig4_confusion_matrix(
    preds: list[int],
    labels: list[int],
    class_map: dict[str, int],
) -> None:
    print("Generating Figure 4: confusion matrixâ€¦")

    n = len(class_map)
    cm = confusion_matrix(labels, preds, labels=list(range(n)))

    # Row-normalise (recall per class); avoid divide-by-zero
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_norm  = np.where(row_sums > 0, cm.astype(float) / row_sums, 0.0)

    fig, ax = plt.subplots(figsize=(12, 10))
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1, aspect="auto",
                   interpolation="nearest")

    cbar = fig.colorbar(im, ax=ax, shrink=0.8, pad=0.02)
    cbar.set_label("Fraction of true-class samples (recall)", fontsize=10)
    cbar.ax.tick_params(labelsize=8)

    # Grid lines to help locate diagonal blocks â€” light, sparse
    tick_gap = 10
    ticks = np.arange(0, n, tick_gap) - 0.5
    ax.set_xticks(ticks, minor=False)
    ax.set_yticks(ticks, minor=False)
    ax.set_xticklabels([str(t + 1) for t in range(0, n, tick_gap)], fontsize=7)
    ax.set_yticklabels([str(t + 1) for t in range(0, n, tick_gap)], fontsize=7)
    ax.grid(which="major", color="white", linewidth=0.4)

    ax.set_xlabel("Predicted class index", fontsize=11)
    ax.set_ylabel("True class index", fontsize=11)
    ax.set_title(
        "Exp 2: Normalised Confusion Matrix (100 classes, row = true label)\n"
        "Diagonal = correct predictions; bright off-diagonal = common confusions",
        fontsize=11, fontweight="bold",
    )

    # Overall accuracy annotation
    acc = sum(p == l for p, l in zip(preds, labels)) / len(labels)
    ax.text(
        0.98, 0.02, f"Top-1 Acc = {acc:.1%}",
        transform=ax.transAxes, ha="right", va="bottom",
        fontsize=10, color="black",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#FFFFCC", edgecolor="#888888"),
    )

    plt.tight_layout()
    out = FIGURES_DIR / "fig4_confusion_matrix.png"
    fig.savefig(str(out), dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved -> {out}")


# --- Figure 5: Per-class F1 ---------------------------------------------------

def fig5_per_class_f1(
    preds: list[int],
    labels: list[int],
    class_map: dict[str, int],
) -> None:
    print("Generating Figure 5: per-class F1â€¦")

    idx_to_gloss = {v: k for k, v in class_map.items()}
    n = len(class_map)
    class_indices = list(range(n))

    precision_arr, recall_arr, f1_arr, support_arr = precision_recall_fscore_support(
        labels, preds, labels=class_indices, average=None, zero_division=0
    )

    # Build sorted dataframe
    rows = [
        {
            "class_index": i,
            "class_name":  idx_to_gloss.get(i, str(i)),
            "precision":   float(precision_arr[i]),
            "recall":      float(recall_arr[i]),
            "f1":          float(f1_arr[i]),
            "support":     int(support_arr[i]),
        }
        for i in class_indices
    ]
    df = pd.DataFrame(rows).sort_values("f1", ascending=False).reset_index(drop=True)

    # Save CSV
    csv_path = FIGURES_DIR / "per_class_metrics_exp2.csv"
    df[["class_name", "precision", "recall", "f1", "support"]].to_csv(
        str(csv_path), index=False, float_format="%.6f"
    )
    print(f"  Saved CSV â†’ {csv_path}")

    # Assign bar colours
    top_n, bot_n = 10, 10
    colors = []
    for rank in range(len(df)):
        if rank < top_n:
            colors.append("#2CA02C") # green - top 10
        elif rank >= len(df) - bot_n:
            colors.append("#D62728") # red - bottom 10
        else:
            colors.append("#1F77B4")   # blue   â€” rest

    fig, ax = plt.subplots(figsize=(10, 24))

    y_pos = np.arange(len(df))
    ax.barh(y_pos, df["f1"].values, color=colors, edgecolor="white", linewidth=0.3)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(df["class_name"].values, fontsize=6.5)
    ax.invert_yaxis()   # highest F1 at the top
    ax.set_xlabel("F1 score", fontsize=11)
    ax.set_title(
        "Exp 2: Per-class F1 Score (100 Auslan Classes, sorted descending)",
        fontsize=12, fontweight="bold",
    )
    ax.set_xlim(0, 1.05)
    ax.xaxis.grid(True, alpha=0.5)
    ax.axvline(df["f1"].mean(), color="black", linestyle="--",
               linewidth=1.2, label=f"Mean F1 = {df['f1'].mean():.3f}")

    # Legend patches
    patches = [
        mpatches.Patch(color="#2CA02C", label=f"Top {top_n} classes"),
        mpatches.Patch(color="#1F77B4", label="Other classes"),
        mpatches.Patch(color="#D62728", label=f"Bottom {bot_n} classes"),
    ]
    ax.legend(handles=patches, loc="lower right", fontsize=9)

    plt.tight_layout()
    out = FIGURES_DIR / "fig5_per_class_f1.png"
    fig.savefig(str(out), dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved -> {out}")

    # Print top/bottom classes to console
    print("\n  Top 10 classes by F1:")
    for _, row in df.head(top_n).iterrows():
        print(f"    {row['class_name']:35s}  F1={row['f1']:.3f}  "
              f"P={row['precision']:.3f}  R={row['recall']:.3f}  n={row['support']}")
    print("\n  Bottom 10 classes by F1:")
    for _, row in df.tail(bot_n).iterrows():
        print(f"    {row['class_name']:35s}  F1={row['f1']:.3f}  "
              f"P={row['precision']:.3f}  R={row['recall']:.3f}  n={row['support']}")


# --- Top-5 accuracy -------------------------------------------------------------

def compute_top5_accuracy(
    class_map: dict[str, int],
    device: torch.device,
    exp2_results: tuple[list[int], list[int], np.ndarray] | None = None,
) -> None:
    print("\nComputing top-5 accuracy for all experiments...")

    loader  = make_test_loader(class_map, batch_size=4)
    summary = []

    for exp, ckpt_path in CHECKPOINTS.items():
        print(f"  Loading {exp} ({ckpt_path.name})...")
        if exp == "Exp2" and exp2_results is not None:
            preds, labels, logits = exp2_results
            print(f"    (reusing cached inference from Fig 4/5)")
        else:
            model  = load_model(ckpt_path, device)
            preds, labels, logits = run_inference(model, loader, device, desc=f"{exp} top-5")
            del model
            torch.cuda.empty_cache()

        top1 = sum(p == l for p, l in zip(preds, labels)) / len(labels)
        top5 = top_k_accuracy(logits, labels, k=5)

        summary.append({"experiment": exp, "top1_acc": top1, "top5_acc": top5})
        print(f"    {exp}  top-1={top1:.4f}  top-5={top5:.4f}")

    # Save CSV
    csv_path = FIGURES_DIR / "top5_accuracy.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["experiment", "top1_acc", "top5_acc"])
        writer.writeheader()
        writer.writerows(summary)
    print(f"\n  Saved â†’ {csv_path}")

    print("\n  Top-5 Accuracy Summary:")
    print(f"  {'Experiment':<12}  {'Top-1':>8}  {'Top-5':>8}")
    print(f"  {'-'*34}")
    for row in summary:
        print(f"  {row['experiment']:<12}  {row['top1_acc']:>7.2%}  {row['top5_acc']:>7.2%}")


# --- Main ----------------------------------------------------------------------

def main() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device   : {device}")
    print(f"Output   : {FIGURES_DIR}")
    print()

    class_map = load_class_map()
    print(f"Classes  : {len(class_map)}")
    print()

    # --- Figures 1 & 2 (no model inference needed) ---
    fig1_loss_curves()
    fig2_accuracy_curves()
    fig3_metrics_comparison()

    # --- Figures 4 & 5 + Exp2 top-5 (run inference once, share results) ---
    print("\nRunning inference for Exp 2 (used for Fig 4, Fig 5, and top-5)...")
    model_exp2 = load_model(CHECKPOINTS["Exp2"], device)
    loader     = make_test_loader(class_map, batch_size=4)
    preds2, labels2, logits2 = run_inference(
        model_exp2, loader, device, desc="Exp2 inference"
    )
    del model_exp2
    torch.cuda.empty_cache()

    fig4_confusion_matrix(preds2, labels2, class_map)
    fig5_per_class_f1(preds2, labels2, class_map)

    # --- Top-5 accuracy for all 4 experiments ---
    compute_top5_accuracy(
        class_map, device, exp2_results=(preds2, labels2, logits2)
    )

    print("\n=== All figures and CSVs generated successfully ===")
    print(f"\nOutput files in {FIGURES_DIR}/")
    for p in sorted(FIGURES_DIR.iterdir()):
        size_kb = p.stat().st_size / 1024
        print(f"  {p.name:<45}  {size_kb:>8.1f} KB")


if __name__ == "__main__":
    main()
