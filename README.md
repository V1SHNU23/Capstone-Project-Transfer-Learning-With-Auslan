# Bridging the Gap Between ASL and Auslan Through Transfer Learning

This project explores the application of transfer learning for word-level sign recognition, specifically bridging the gap between American Sign Language (ASL) and Australian Sign Language (Auslan). We utilize an I3D model, pretrained on the WLASL dataset, and fine-tune it on a 100-class subset of the MM-WLAuslan dataset.

## Folder Structure Overview

```
.
├── checkpoints/             # Training logs and saved model weights (*.pt gitignored)
│   ├── experimentN_best_model.pt        # Best weights per experiment (gitignored)
│   └── pretrained/archived/asl2000/
│       └── FINAL_nslt_2000_iters=5104_top1=32.48_top5=57.31_top10=66.31.pt
├── data/                    # Dataset files — gitignored, not included in repo
│   ├── Annotations/         # Annotation files
│   ├── class_map.json       # Mapping of class IDs to labels
│   └── ...
├── figures/                 # Generated figures and plots
├── gradcam_outputs/         # Grad-CAM visualization outputs
├── models/                  # I3D model definition
│   └── i3d.py
├── sample_data/             # Place 2–3 short test MP4 clips here for the demo
│   └── README.md
├── capstone_demo.ipynb      # Google Colab demo notebook
├── train.py                 # Script for training the model
├── evaluate.py              # Script for evaluating the model
├── gradcam.py               # Script for generating Grad-CAM visualizations
├── generate_figures.py      # Script for generating various figures
├── .gitignore               # Specifies intentionally untracked files to ignore
└── requirements.txt         # Project dependencies
```

## Environment Requirements

- Python
- PyTorch 2.6.0+cu124
- CUDA 12.4
- NVIDIA RTX 3080 (or equivalent GPU with at least 10GB VRAM)

## How to Run

1.  **Training**: Execute `train.py` to train the model.
    ```bash
    python train.py
    ```

2.  **Evaluation**: Run `evaluate.py` to assess the model's performance.
    ```bash
    python evaluate.py
    ```

3.  **Grad-CAM**: Use `gradcam.py` to generate Grad-CAM visualizations for model interpretability.
    ```bash
    python gradcam.py
    ```

4.  **Figure Generation**: Execute `generate_figures.py` to create various plots and figures.
    ```bash
    python generate_figures.py
    ```

## Dataset Information

The MM-WLAuslan dataset is not included in this repository due to its size. It can be obtained from the UQ Computer Vision Lab at the following link:

[MM-WLAuslan Dataset](https://uq-cvlab.github.io/MM-WLAuslan-Dataset/)

## Colab Demo (`capstone_demo.ipynb`)

Open `capstone_demo.ipynb` in Google Colab to run inference on a single clip without setting up a local environment.

**Before running the notebook, you must edit the Config cell (Cell 2) and set these three paths to match your own Google Drive:**

| Variable | Description | Example Drive path |
|----------|-------------|-------------------|
| `CHECKPOINT_PATH` | Trained model weights (`.pt`) | `MyDrive/capstone/experiment2_best_model.pt` |
| `SAMPLE_CLIP_PATH` | Test clip (`.mp4`) to classify | `MyDrive/capstone/sample_clip.mp4` |
| `CLASS_MAP_PATH` | Gloss-to-index map (in repo at `data/class_map.json`) | `MyDrive/capstone/class_map.json` |

The default paths in the notebook are **examples only** — they will not work until you upload your files to Google Drive and update the paths accordingly.
