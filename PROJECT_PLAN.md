# Construction PPE — Classical CV Project Plan

**Goal:** Detect only **helmet** (class 0) and **vest** (class 2) using classical image processing + classical machine learning (KNN, ANN/MLP, Random Forest, XGBoost). **No deep learning.**

**Dataset:** `construction-ppe.ndjson` → downloaded to `construction-ppe-images/`
- `training/` — 810 images
- `testing/` — 202 images (originally the `val` split)

**Core decision (from design discussion):** Use **region-based segmentation** (color in HSV/Lab + morphology + connected components) as the primary segmenter. Use **boundary/edge info only as a secondary cue** (shape verification for helmets, watershed for splitting merged blobs).

---

## Recommended folder structure

```
construction-ppe-images/
├── training/            # images (done)
├── testing/             # images (done)
├── labels/
│   ├── training/        # boxes.csv (image,class,x_center,y_center,w,h)
│   └── testing/
├── crops/
│   ├── helmet_pos/      # positive crops
│   ├── helmet_neg/      # hard negatives
│   ├── vest_pos/
│   └── vest_neg/
├── features/            # cached feature CSVs (per class)
├── models/              # saved .pkl / .json models
├── outputs/             # predictions, metrics, plots
└── scripts/             # python scripts
```

---

## Phase 0 — Environment & Setup

- [x] **T0.1** Create a Python environment (3.10+).
  - Tip: `python -m venv .venv` then activate it.
- [x] **T0.2** Install dependencies: `opencv-python`, `numpy`, `pandas`, `scikit-learn`, `scikit-image`, `xgboost`, `matplotlib`, `joblib`.
- [x] **T0.3** Create the folder structure above.
- [x] **T0.4** Set a global random seed (e.g. 42) everywhere for reproducibility.

> **Tip:** Work on a small subset (e.g. 50 images) end-to-end first, then scale up. Debugging on 1,012 images is slow.

---

## Phase 1 — Data Preparation (labels + crops)

- [x] **T1.1** Parse `construction-ppe.ndjson` and export a plain **bounding-box table (CSV)**.
  - For each `image` entry, read `annotations.boxes` = `[class_id, x_center, y_center, width, height]` (normalized 0–1).
  - Keep only `class_id == 0` (helmet) and `class_id == 2` (vest).
  - Optionally remap to `0 = helmet`, `1 = vest`.
  - Write `labels/training/boxes.csv` and `labels/testing/boxes.csv` with columns: `image,class,x_center,y_center,width,height` (also store pixel coords if you prefer).

> **Tip:** The boxes are already normalized center-format, so no conversion math is needed — just filter and write to CSV. Keep everything in plain CSV/pandas; no detector-specific format.

- [x] **T1.2** Build a **label summary**: count helmets/vests per split, box size distribution, aspect ratios.
- [x] **T1.3** Extract **positive crops** (one file per box, with a small padding margin) into `crops/helmet_pos` and `crops/vest_pos`.
- [x] **T1.4** Extract **hard negatives** (background/person regions without the target class) into `crops/*_neg`.
  - Use IoU < 0.3 against target boxes to define negatives.
- [x] **T1.5** Visually inspect a random sample of crops (save a montage).

> **Tip:** Class imbalance is normal (many more "not helmet" regions). Keep a negatives:positives ratio around 1:1 to 3:1, and report the ratio.

---

## Phase 2 — Segmentation (region-based, primary)

- [x] **T2.1** Implement preprocessing: resize + bilateral/Gaussian blur.
- [x] **T2.2** Implement **HSV (and Lab) color thresholding**.
  - Vest: high-saturation yellow/orange/green hue bands.
  - Helmet: multiple hue bands (yellow/red/blue) + separate handling for white/black.
- [x] **T2.3** Morphological cleanup: opening (remove specks) + closing (fill holes).
- [x] **T2.4** Connected components → candidate regions; filter by area and aspect ratio.
- [x] **T2.5** Implement **watershed on distance transform** to split merged blobs (secondary boundary cue).
- [x] **T2.6** Tune thresholds on the **validation subset only** (never on testing).
- [x] **T2.7** Save segmentation overlays for a sample to inspect quality.

> **Tip:** Tune color thresholds in HSV, not RGB — HSV is far more robust to lighting changes.

> **Tip:** White helmets are the hard case. Add a **shape/position check** (dome/arc + top-of-person) rather than relying on color alone.

---

## Phase 3 — Feature Extraction

- [x] **T3.1** For each candidate region/crop compute features:
  - Color histograms (HSV + Lab)
  - Area, aspect ratio, extent, solidity
  - Hu moments (shape)
  - HOG (edge/gradient descriptor)
  - LBP (texture)
  - Edge density (Canny)
  - Relative position (e.g. vertical position within person/ROI)
- [x] **T3.2** Assemble a labeled feature table per class (`features/helmet_*.csv`, `features/vest_*.csv`).
- [x] **T3.3** Cache features to disk so training is fast and repeatable.
- [x] **T3.4** Standardize/scale features (fit scaler on train only, apply to test).

> **Tip:** Cache features once; retraining RF/XGBoost/KNN/ANN then takes seconds.

---

## Phase 4 — Model Training (classical ML)

- [x] **T4.1** Split train/test using the existing folders (do **not** reshuffle across splits).
- [x] **T4.2** Train a **Random Forest** baseline.
- [x] **T4.3** Train **XGBoost** (expected best performer on tabular features).
- [x] **T4.4** Train **KNN** baseline (for comparison).
- [x] **T4.5** Train **ANN / MLPClassifier** (small, e.g. 1–2 hidden layers) for comparison.
- [x] **T4.6** Use cross-validation (e.g. 5-fold on train) for hyperparameter tuning.
- [x] **T4.7** Save the best model per class to `models/`.

> **Tip:** Expected ranking for this feature set: **XGBoost ≈ RF > ANN > KNN**. Use KNN/ANN mainly as comparison baselines.

> **Tip:** Train **one binary model per class** (helmet vs not, vest vs not) — simpler and easier to tune than a single multi-class model.

---

## Phase 5 — Evaluation

- [x] **T5.1** Compute per-class **precision, recall, F1**, and confusion matrix on the testing split.
- [x] **T5.2** Evaluate at the **detection level**: match predicted boxes to ground-truth boxes with IoU ≥ 0.5; compute mAP-like precision/recall.
- [x] **T5.3** Compare all four models (RF, XGBoost, KNN, ANN) in one table.
- [x] **T5.4** Analyze failure cases (false positives / false negatives) with example images.
- [x] **T5.5** Save metrics + plots to `outputs/`.

> **Tip:** Report both **classification metrics** (on crops) and **detection metrics** (on full images after segmentation) — they tell different stories.

---

## Phase 6 — Inference Pipeline

- [x] **T6.1** Build end-to-end inference: image → segmentation → candidate boxes → features → classifier → final detections.
- [x] **T6.2** Add non-maximum suppression (NMS) to merge overlapping candidate boxes.
- [x] **T6.3** Draw labeled boxes (helmet/vest) and save annotated output images.
- [x] **T6.4** Measure runtime per image.
- [x] **T6.5** Run on a sample of testing images and visually verify.

> **Tip:** Keep the segmentation + classifier thresholds configurable in one config file so you can retune without editing code.

---

## Phase 7 — Documentation & Deliverables

- [x] **T7.1** Write a short README: how to run each phase.
- [x] **T7.2** Produce a final results table (model × class × metrics).
- [x] **T7.3** Produce a visual gallery of good and bad detections.
- [x] **T7.4** Note limitations (white helmets, occlusion, lighting) and possible improvements.

---

## Quick tips recap

- Region-based **color segmentation first**; edges only as refinement.
- Tune everything on **validation**, report on **testing**.
- **Cache features** to make experimentation fast.
- Prefer **RF / XGBoost**; keep KNN/ANN as baselines.
- Train **one binary model per class**.
- Handle **white helmets** with shape + position, not color alone.
- Start small (50 images) end-to-end, then scale to all 1,012.

---

## Acceptance criteria (definition of done)

- Labels exported for both splits, filtered to helmet + vest.
- Segmentation produces reasonable candidate boxes on a visual sample.
- Features cached for both classes.
- All four models trained and compared on the testing split.
- Detection-level precision/recall/F1 reported per class.
- End-to-end inference script runs on new images and saves annotated outputs.
