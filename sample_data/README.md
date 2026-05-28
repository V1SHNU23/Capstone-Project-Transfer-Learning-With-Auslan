# sample_data/

Place 2–3 short MP4 test clips in this folder to quickly demonstrate the
trained model without needing the full MM-WLAuslan dataset.

## Why are there no clips here?

Raw Auslan sign-language video clips are typically 2–10 MB each. Including
even a handful in the Git repository would make cloning slow for everyone.
Instead, please obtain clips from one of the sources below and drop them here.

---

## Where to get sample clips

### Option A — From your own copy of MM-WLAuslan (recommended)

If you have downloaded the MM-WLAuslan dataset and built the 100-class subset,
copy 2–3 `.mp4` test clips directly into this folder.
High-confidence examples from Experiment 2: `BUTTERFLY_STROKE`, `OBLIVIOUS`, `JOCKEY`
— see `gradcam_outputs/gradcam_summary.csv` for exact filenames.

### Option B — Record your own short clips

Film yourself signing (or use any short MP4) and rename the file descriptively,
e.g. `my_clip.mp4`. The model will still run; you just won't get a
"correct" prediction unless the clip matches one of the 100 Auslan glosses.

---

## Expected format

| Property | Value |
|----------|-------|
| Container | `.mp4` (H.264 recommended) |
| Duration | Any length; the loader uniformly samples exactly **64 frames** |
| Resolution | Any; frames are **resized to 224 × 224** during preprocessing |
| Colour space | RGB (OpenCV converts from BGR automatically) |
| Audio | Not used; stripped during loading |

---

## Expected folder layout for the Colab demo

```
sample_data/
├── README.md        ← this file
├── clip_1.mp4       ← your test clips go here (add 2–3)
└── clip_2.mp4
```

Upload the clip(s) you want to test to `MyDrive/capstone/` in Google Drive,
then update `SAMPLE_CLIP_PATH` in the **Config** cell of `capstone_demo.ipynb`.

---

## Dataset citation

Full dataset: **MM-WLAuslan** — Multi-View Multi-Modal Word-Level Australian Sign Language Recognition Dataset
<https://uqcvlab.github.io/MM-WLAuslan-Dataset/>

> Hu, H. et al. (2023). MM-WLAuslan: Multi-View Multi-Modal Word-Level Australian
> Sign Language Recognition Dataset.
