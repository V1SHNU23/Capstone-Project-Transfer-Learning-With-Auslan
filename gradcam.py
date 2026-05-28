"""
3-D Grad-CAM visualisation for the trained I3D model.

Hooks into `Mixed_5c` — the last InceptionModule immediately before the
global-average-pool in the I3D forward pass — and computes channel-weighted
attention maps for correctly-classified test samples.

Usage
-----
python gradcam.py
"""

import csv
import json
import sys
from pathlib import Path

import cv2  # noqa: F401  (imported via train._load_frames; kept here for clarity)
import matplotlib
matplotlib.use("Agg")          # non-interactive / headless-safe backend
import matplotlib.cm as cm
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

from models.i3d import InceptionI3d
from train import _load_frames   # reuse the exact same frame-loading logic as training

# ── Paths & constants ─────────────────────────────────────────────────────────
CHECKPOINT    = ROOT / "checkpoints" / "experiment2_best_model.pt"
CLASS_MAP     = ROOT / "data" / "class_map.json"
METADATA_CSV  = ROOT / "data" / "subset_metadata.csv"
DATA_DIR      = ROOT / "data" / "subset" / "test"
OUTPUT_DIR    = ROOT / "gradcam_outputs"

NUM_FRAMES    = 64
FRAME_INDICES = [8, 24, 40, 56]   # 4 evenly-spaced visualisation frames
NUM_SAMPLES   = 8                  # one correctly-predicted sample per class
TARGET_LAYER  = "Mixed_5c"        # last conv block before global-avg-pool

HEATMAP_ALPHA = 0.4               # blend weights for Grad-CAM overlay
ORIG_ALPHA    = 0.6


# ── Model loading ─────────────────────────────────────────────────────────────

def load_model(
    checkpoint_path: Path,
    num_classes: int,
    device: torch.device,
) -> InceptionI3d:
    """
    Load the fine-tuned I3D checkpoint produced by train.py.
    The checkpoint stores 'model_state_dict', 'num_classes', 'epoch', 'val_acc'.
    """
    model = InceptionI3d(num_classes=400)
    state = torch.load(str(checkpoint_path), map_location="cpu", weights_only=False)

    if isinstance(state, dict) and "model_state_dict" in state:
        ckpt_classes = state.get("num_classes", num_classes)
        model.replace_logits(ckpt_classes)
        model.load_state_dict(state["model_state_dict"])
        print(
            f"Loaded checkpoint  epoch={state.get('epoch','?')}  "
            f"val_acc={state.get('val_acc', 0.0):.4f}  "
            f"num_classes={ckpt_classes}"
        )
        # If class map has a different count, swap the head
        if ckpt_classes != num_classes:
            model.replace_logits(num_classes)
            print(f"  (head replaced: {ckpt_classes} → {num_classes} classes)")
    else:
        # Fallback: treat as raw backbone weights
        model.load_pretrained(str(checkpoint_path))
        model.replace_logits(num_classes)

    model.to(device)
    model.eval()   # eval mode: BN uses running stats, dropout disabled
    return model   # NOTE: gradients remain enabled for Grad-CAM backward pass


# ── 3-D Grad-CAM ──────────────────────────────────────────────────────────────

class GradCAM3D:
    """
    3-D Grad-CAM for I3D.

    Registers forward and backward hooks on a named InceptionModule attribute
    of the model.  Each __call__ performs a fresh forward + backward pass and
    returns a (T, H, W) attention map in [0, 1] upsampled to input dimensions.

    Algorithm
    ---------
    1. Forward pass → predicted class score.
    2. Backward pass → gradients w.r.t. target-layer activations.
    3. Global-average-pool gradients over (T', H', W') → per-channel weights α_k.
    4. Weighted sum of activation maps: Σ_k α_k · A^k.
    5. ReLU (discard negative contributions).
    6. Trilinear upsample to (T, H, W) and normalise to [0, 1].
    """

    def __init__(self, model: InceptionI3d, layer_name: str) -> None:
        self.model      = model
        self.layer_name = layer_name
        self._features: torch.Tensor | None  = None
        self._gradients: torch.Tensor | None = None
        self._register_hooks()

    def _register_hooks(self) -> None:
        layer = getattr(self.model, self.layer_name)

        def _fwd(module, inp, output):
            # output : (B, C, T', H', W')
            self._features = output

        def _bwd(module, grad_input, grad_output):
            # grad_output[0] : gradient of loss w.r.t. module output (B, C, T', H', W')
            self._gradients = grad_output[0]

        layer.register_forward_hook(_fwd)
        layer.register_full_backward_hook(_bwd)

    def __call__(
        self, clip: torch.Tensor
    ) -> tuple[np.ndarray, int, float]:
        """
        Parameters
        ----------
        clip : (1, 3, T, H, W) float32 tensor on the correct device,
               normalised to [-1, 1] exactly as during training.

        Returns
        -------
        cam  : (T, H, W) float32 in [0, 1]
        pred : predicted class index
        conf : softmax confidence of predicted class
        """
        self.model.zero_grad()

        logits = self.model(clip)                       # (1, num_classes)
        probs  = torch.softmax(logits, dim=1)
        pred   = int(logits.argmax(dim=1).item())
        conf   = float(probs[0, pred].item())

        # Back-propagate the predicted-class score
        logits[0, pred].backward()

        features  = self._features.detach()             # (1, C, T', H', W')
        gradients = self._gradients.detach()            # (1, C, T', H', W')

        # α_k = global-average-pool of gradients (Eq. 1 in Selvaraju et al.)
        weights = gradients.mean(dim=[2, 3, 4], keepdim=True)  # (1, C, 1, 1, 1)

        # Weighted combination → CAM volume
        cam = (weights * features).sum(dim=1, keepdim=True)    # (1, 1, T', H', W')
        cam = F.relu(cam)

        # Trilinear upsample to input (T, H, W)
        T, H, W = clip.shape[2], clip.shape[3], clip.shape[4]
        cam = F.interpolate(
            cam, size=(T, H, W), mode="trilinear", align_corners=False
        )
        cam = cam.squeeze().cpu().numpy()                       # (T, H, W)

        # Normalise to [0, 1]
        mn, mx = cam.min(), cam.max()
        if mx - mn > 1e-8:
            cam = (cam - mn) / (mx - mn)
        else:
            cam = np.zeros_like(cam)

        return cam, pred, conf


# ── Video / frame helpers ─────────────────────────────────────────────────────

def load_video(video_path: Path) -> tuple[np.ndarray, torch.Tensor]:
    """
    Load and preprocess a video exactly as the training pipeline does.

    Returns
    -------
    frames_u8 : (T, H, W, 3) uint8  RGB  — kept for visualisation
    tensor    : (1, 3, T, H, W) float32  — normalised to [-1, 1]
    """
    frames = _load_frames(video_path, NUM_FRAMES)        # (T, H, W, 3) uint8 RGB
    normed = frames.astype(np.float32) / 127.5 - 1.0    # [-1, 1]
    tensor = torch.from_numpy(
        np.ascontiguousarray(normed.transpose(3, 0, 1, 2))
    ).unsqueeze(0)                                        # (1, 3, T, H, W)
    return frames, tensor


def overlay_heatmap(frame_rgb: np.ndarray, heatmap: np.ndarray) -> np.ndarray:
    """
    Alpha-blend a jet-coloured heatmap over an RGB uint8 frame.

    frame_rgb : (H, W, 3) uint8
    heatmap   : (H, W)    float32 in [0, 1]
    """
    hm_rgb  = (cm.jet(heatmap)[:, :, :3] * 255.0).astype(np.float32)
    blended = ORIG_ALPHA * frame_rgb.astype(np.float32) + HEATMAP_ALPHA * hm_rgb
    return np.clip(blended, 0, 255).astype(np.uint8)


# ── Metrics ───────────────────────────────────────────────────────────────────

def compute_center_attention(cam: np.ndarray) -> float:
    """
    Mean Grad-CAM activation in the centre 50 % spatial region
    (H//4 : 3*H//4,  W//4 : 3*W//4), averaged over all T frames.

    Used as a rough proxy for whether the model attends to the signer's hands,
    which typically occupy the centre of the frame.
    """
    T, H, W = cam.shape
    h0, h1  = H // 4, 3 * H // 4
    w0, w1  = W // 4, 3 * W // 4
    return float(cam[:, h0:h1, w0:w1].mean())


# ── Sample selection ──────────────────────────────────────────────────────────

def pick_correct_samples(
    class_map: dict[str, int],
    gradcam_fn: GradCAM3D,
    device: torch.device,
    n: int = 8,
) -> list[dict]:
    """
    Iterate the shuffled test set and collect the first *n* correctly-classified
    samples, each from a distinct class.  The Grad-CAM map is computed here and
    stored in each sample dict so it does not need to be recomputed later.
    """
    import pandas as pd

    df = pd.read_csv(METADATA_CSV)
    df = (df[(df["split"] == "test") & (df["gloss"].isin(class_map))]
          .reset_index(drop=True)
          .sample(frac=1, random_state=42)
          .reset_index(drop=True))

    idx_to_gloss = {v: k for k, v in class_map.items()}
    selected: list[dict] = []
    seen_classes: set[str] = set()

    for _, row in df.iterrows():
        if len(selected) >= n:
            break

        gloss = row["gloss"]
        if gloss in seen_classes:
            continue

        label_id   = class_map[gloss]
        video_path = DATA_DIR / row["filename"]

        if not video_path.exists():
            print(f"  [missing] {video_path.name}")
            continue

        try:
            frames, tensor = load_video(video_path)
        except Exception as exc:
            print(f"  [load-error] {video_path.name}: {exc}")
            continue

        cam, pred, conf = gradcam_fn(tensor.to(device))

        if pred != label_id:
            print(f"  [wrong] {gloss!r:30s} pred={idx_to_gloss.get(pred,'?')!r} conf={conf:.3f}")
            continue

        selected.append(dict(
            filename   = row["filename"],
            class_name = gloss,
            label_id   = label_id,
            pred_id    = pred,
            pred_name  = idx_to_gloss[pred],
            confidence = conf,
            frames     = frames,
            cam        = cam,
        ))
        seen_classes.add(gloss)
        print(f"  [ok]    {gloss!r:30s} pred={idx_to_gloss[pred]!r} conf={conf:.3f}")

    return selected


# ── Figure generation ─────────────────────────────────────────────────────────

def save_figure(sample: dict, sample_id: int, center_att: float) -> Path:
    """
    Save a 2×4 grid:
      top row    — original frames at FRAME_INDICES
      bottom row — Grad-CAM overlays at the same frames
    """
    frames = sample["frames"]   # (T, H, W, 3) uint8
    cam    = sample["cam"]      # (T, H, W) float32 in [0, 1]

    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    fig.suptitle(
        f"Class: {sample['class_name']}  |  Pred: {sample['pred_name']}  "
        f"|  Conf: {sample['confidence']:.2%}  |  Centre Attention: {center_att:.3f}",
        fontsize=12,
        fontweight="bold",
    )

    for col, fi in enumerate(FRAME_INDICES):
        axes[0, col].imshow(frames[fi])
        axes[0, col].set_title(f"Frame {fi}", fontsize=9)
        axes[0, col].axis("off")

        overlay = overlay_heatmap(frames[fi], cam[fi])
        axes[1, col].imshow(overlay)
        axes[1, col].set_title(f"Grad-CAM  frame {fi}", fontsize=9)
        axes[1, col].axis("off")

    plt.tight_layout()

    safe_name = (
        sample["class_name"]
        .replace(" ", "_")
        .replace("/", "-")
        .replace("(", "")
        .replace(")", "")
    )
    out_path = OUTPUT_DIR / f"gradcam_{safe_name}_{sample_id:02d}.png"
    fig.savefig(str(out_path), dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device        : {device}")
    print(f"Checkpoint    : {CHECKPOINT}")
    print(f"Hook layer    : model.{TARGET_LAYER}  "
          f"(last InceptionModule, output (B, 1024, T/8, H/32, W/32))")
    print(f"Output dir    : {OUTPUT_DIR}")
    print()

    # ── Class map ─────────────────────────────────────────────────────────────
    with open(CLASS_MAP, encoding="utf-8") as f:
        class_map: dict[str, int] = json.load(f)
    num_classes = len(class_map)
    print(f"Classes       : {num_classes}")

    # ── Model + hooks ─────────────────────────────────────────────────────────
    model   = load_model(CHECKPOINT, num_classes, device)
    gradcam = GradCAM3D(model, TARGET_LAYER)

    # ── Sample selection (with inline Grad-CAM computation) ───────────────────
    print(f"\nSearching test set for {NUM_SAMPLES} correctly-classified samples "
          f"(one per class)…")
    samples = pick_correct_samples(class_map, gradcam, device, NUM_SAMPLES)
    print(f"\nSelected {len(samples)} / {NUM_SAMPLES} sample(s).")

    if not samples:
        print("\nERROR: no correctly-classified test samples found.  Cannot generate output.")
        return

    # ── Generate figures & summary ────────────────────────────────────────────
    summary_rows: list[dict] = []
    png_files:    list[str]  = []

    for i, sample in enumerate(samples):
        center_att = compute_center_attention(sample["cam"])
        out_path   = save_figure(sample, i, center_att)
        png_files.append(out_path.name)

        summary_rows.append({
            "sample_id"                       : i,
            "class_name"                      : sample["class_name"],
            "predicted_class"                 : sample["pred_name"],
            "confidence"                      : f"{sample['confidence']:.6f}",
            "mean_attention_in_center_region" : f"{center_att:.6f}",
        })
        print(f"  [{i:02d}] {out_path.name}  center_att={center_att:.4f}")

    # ── Summary CSV ───────────────────────────────────────────────────────────
    csv_path = OUTPUT_DIR / "gradcam_summary.csv"
    fields   = [
        "sample_id", "class_name", "predicted_class",
        "confidence", "mean_attention_in_center_region",
    ]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(summary_rows)

    # ── Report ────────────────────────────────────────────────────────────────
    print(f"\n--- gradcam_summary.csv ---")
    with open(csv_path, encoding="utf-8") as f:
        print(f.read())

    mean_ca = np.mean(
        [float(r["mean_attention_in_center_region"]) for r in summary_rows]
    )
    print(f"Mean center attention (all samples): {mean_ca:.4f}")

    print(f"\nGenerated PNG files ({len(png_files)}):")
    for name in png_files:
        print(f"  gradcam_outputs/{name}")

    print("\nDone.")


if __name__ == "__main__":
    main()
