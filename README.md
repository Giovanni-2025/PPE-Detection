# Construction PPE Detection — Classical Computer Vision & Machine Learning

End-to-end **classical computer vision + classical machine learning** pipeline for detecting **safety helmets** (`class 0`) and **high-visibility vests** (`class 1`, remapped from original `class 2`) on the Ultralytics Construction-PPE dataset (**810 training** images, **202 testing** images) — **no deep learning**.

---

## Architecture Overview

1. **Region-Based Segmentation (Primary)**:
   - Resize (`max_side = 1024`) + edge-preserving bilateral filtering.
   - Multi-band **HSV + CIE Lab** (`OR` fusion, tuned on validation) color thresholding:
     - *Helmet*: yellow, orange, red, blue, green hue bands + low-chroma **white** and **black** bands gated by dome geometry (`aspect`, `solidity`, top-vs-bottom dome profile) and contextual support below (skin or high-vis vest pixels).
     - *Vest*: high-visibility fluorescent yellow-green and orange bands.
   - Morphological opening (`3×3` ellipse) to remove speckle noise + multi-scale morphological closing (`[5, 13, 25]` for helmets; `[9, 21, 41, 61]` for vests) to bridge reflective stripes and straps.
   - Connected components filtered by area, aspect ratio, and solidity.
2. **Boundary / Shape Refinement (Secondary)**:
   - **Watershed on Euclidean distance transform** to split merged adjacent helmets/vests when blob solidity drops below threshold.
   - **Dome + top-of-person check** for white/black helmets.
3. **Hand-Crafted Feature Extraction** (`435` features for helmet, `430` for vest):
   - HSV (18+8+8 bins) and Lab (8+8+8 bins) color histograms + channel means/stds.
   - Per-band mask fill ratios, dominant blob extent, solidity, aspect ratio, dome ratio, and log-transformed **Hu moments** (7 invariants).
   - Relative box geometry (`w/h`, `w/W`, `h/H`, `log(area / img_area)`, normalized center `cx, cy`).
   - **HOG** (`64×64` patch, `16×16` cells, `2×2` blocks, 9 orientations → 324 dims), uniform **LBP** histogram (10 bins), and **Canny** edge density.
   - Spatial context ratios (vest/skin below box; helmet/white/skin above box).
4. **Binary Classical Classifiers (One per Class)**:
   - **Random Forest**, **XGBoost**, **KNN** (with 40-component PCA), and **ANN (`MLPClassifier`)**, each wrapped in a `StandardScaler` pipeline (fit on training folds only).
   - Tuned via **5-fold `GroupKFold`** cross-validation (grouped by image to prevent crop leakage across folds).
   - Per-model detection confidence thresholds tuned strictly on the held-out **validation subset** (162 of the 810 training images), never on the 202 testing images.
   - Greedy **Non-Maximum Suppression (NMS)** (`IoU = 0.4`) at inference.

---

## Project Layout

```text
PPE-Detection/
├── .venv/                         # Python 3.13 virtual environment
├── construction-ppe.ndjson        # Source annotations (1,012 images)
├── construction-ppe-dataset/      # Raw images (images/train: 810, images/val: 202)
├── PROJECT_PLAN.md                # Completed phase-by-phase checklist
└── construction-ppe-images/
    ├── config.yaml                # Base pipeline & hyperparameter configuration
    ├── tuned.yaml                 # Segmentation parameters tuned on validation subset
    ├── run_all.ps1                # One-command full pipeline runner (PowerShell)
    ├── labels/
    │   ├── training/              # boxes.csv (1,298 helmets, 1,482 vests), images.csv, persons.csv
    │   └── testing/               # boxes.csv (298 helmets, 342 vests), images.csv, persons.csv
    ├── crops/                     # Extracted positive & hard-negative crops (~2.2-2.4 : 1 neg:pos)
    │   ├── helmet_pos/            # 1,596 crops
    │   ├── helmet_neg/            # 3,678 hard-negative crops
    │   ├── vest_pos/              # 1,824 crops
    │   └── vest_neg/              # 4,057 hard-negative crops
    ├── features/                  # Cached feature tables (.pkl full cache + .csv 3:1 sampled tables)
    ├── models/                    # Trained RF, XGBoost, KNN, MLP pipelines + best_<cls>.pkl + summary JSON
    ├── outputs/                   # Metrics CSVs/MDs, plots, overlays, galleries, inference outputs
    └── scripts/
        ├── ppe_common.py          # Config, seeding (seed=42), IoU, NMS, AP, visualization helpers
        ├── segmentation.py        # Preprocess, HSV/Lab masks, morphology, CC, watershed, dome check
        ├── features.py            # HSV/Lab hist, shape/Hu, HOG, LBP, Canny, spatial context
        ├── detection_eval.py      # Per-image NMS + greedy IoU matching + VOC all-point AP
        ├── 01_prepare_labels.py   # Phase 0-1: parse ndjson -> CSVs + label summary
        ├── 02_tune_segmentation.py# Phase 2: coordinate-descent tuning on validation subset
        ├── 03_segmentation_overlays.py # Phase 2: save mask + candidate + GT overlays
        ├── 04_extract_crops.py    # Phase 1: save positive & hard-negative crops + montages
        ├── 05_extract_features.py # Phase 3: compute & cache features for all 1,012 images
        ├── 06_train_models.py     # Phase 4: 5-fold GroupKFold CV + validation threshold tuning
        ├── 07_evaluate.py         # Phase 5 & 7: crop + detection metrics, PR/CM plots, galleries
        └── 08_infer.py            # Phase 6: end-to-end detector CLI + per-stage runtime benchmark
```

---

## How to Run Each Phase (T7.1)

Activate the virtual environment from the repository root (`D:\Projects\PPE-Detection`):

```powershell
.\.venv\Scripts\Activate.ps1
cd construction-ppe-images\scripts
```

Run individual phases in order (or run `..\run_all.ps1` to execute everything end to end):

```powershell
# Phase 1: Parse construction-ppe.ndjson -> labels/{training,testing}/boxes.csv + label summary
python 01_prepare_labels.py

# Phase 2: Tune segmentation on the validation subset only (writes ../tuned.yaml) + save overlays
python 02_tune_segmentation.py --n-images 100
python 03_segmentation_overlays.py --n 16

# Phase 1 (T1.3-T1.5): Extract positive & hard-negative crops (IoU < 0.3) + crop montages
python 04_extract_crops.py

# Phase 3: Extract & cache 430-435 features per candidate/GT box across training & testing splits
python 05_extract_features.py

# Phase 4: Train Random Forest, XGBoost, KNN, and ANN (MLP) with 5-fold GroupKFold CV
python 06_train_models.py

# Phase 5 & 7: Compute crop + detection metrics on testing (202 images), plots, and galleries
python 07_evaluate.py

# Phase 6: End-to-end inference on sample test images, a single image, or any folder
python 08_infer.py --n 12
python 08_infer.py --input path\to\image_or_folder --out ..\outputs\custom_infer
```

All segmentation bands, morphological kernels, feature settings, and NMS/IoU thresholds live in `construction-ppe-images/config.yaml` (with validation-tuned overrides in `construction-ppe-images/tuned.yaml`).

---

## Final Results on the Testing Split — 202 Images (T7.2)

- **Ground-truth test boxes**: `298` helmets across 147 images; `342` vests across 159 images.
- **Segmentation candidate-recall upper bound (`IoU >= 0.5`)**: `57.0%` for **helmet** (~88.9 candidates/image), `79.8%` for **vest** (~30.6 candidates/image).
- **Best model for both classes**: **XGBoost** (`helmet`: `det F1 = 0.622`, `AP50 = 0.523`, `Precision = 83.1%`; `vest`: `det F1 = 0.761`, `AP50 = 0.736`, `Precision = 86.3%`).

### Model × Class Comparison Table

| Class | Model | Crop P | Crop R | Crop F1 | Crop ROC-AUC | Det Threshold | Det Precision | Det Recall | Det F1 | Det AP@0.5 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **helmet** | **XGBoost** *(best)* | 0.985 | 0.910 | **0.946** | **0.996** | 0.900 | **0.831** | 0.497 | **0.622** | **0.523** |
| **helmet** | Random Forest | 0.985 | 0.757 | 0.856 | 0.987 | 0.525 | 0.694 | 0.456 | 0.551 | 0.479 |
| **helmet** | ANN (MLP) | 0.971 | 0.906 | 0.937 | 0.993 | 0.875 | 0.572 | **0.517** | 0.543 | 0.484 |
| **helmet** | KNN (PCA-40) | 0.900 | 0.863 | 0.881 | 0.975 | 0.725 | 0.536 | 0.480 | 0.506 | 0.462 |
| **vest** | **XGBoost** *(best)* | 0.955 | 0.932 | **0.943** | **0.996** | 0.950 | **0.863** | 0.681 | **0.761** | **0.736** |
| **vest** | ANN (MLP) | 0.942 | 0.898 | 0.919 | 0.991 | 0.925 | 0.749 | **0.699** | 0.723 | 0.712 |
| **vest** | Random Forest | 0.958 | 0.818 | 0.883 | 0.990 | 0.600 | 0.764 | 0.652 | 0.703 | 0.683 |
| **vest** | KNN (PCA-40) | 0.817 | 0.933 | 0.871 | 0.982 | 0.775 | 0.627 | 0.678 | 0.652 | 0.671 |

> **Why report both crop and detection metrics?** On pre-cropped 3:1 datasets, all models achieve `0.86–0.95` F1 (`0.975–0.996` AUC). On full images (~31–89 noisy region proposals per image), calibration and false-positive rejection matter heavily: **XGBoost** suppresses background look-alikes far better than KNN/MLP while retaining **87.1%** (`0.497 / 0.570`) of segmented helmet recall and **85.3%** (`0.681 / 0.798`) of segmented vest recall.

### Detection Recall by Ground-Truth Box Size (`sqrt(w * h)` in original pixels, XGBoost)

| Class | Large (`>= 96 px`) | Medium (`32-96 px`) | Small (`< 32 px`) |
|---|---:|---:|---:|
| **helmet** | **75.7%** (148 boxes) | 25.4% (59 boxes) | 23.1% (91 boxes) |
| **vest** | **80.9%** (199 boxes) | **60.3%** (116 boxes) | 7.4% (27 boxes) |

### End-to-End Runtime (`08_infer.py`, 12 test images, `max_side = 1024`)

- **Mean total runtime**: **0.684 s / image**
  - Preprocessing + HSV/Lab masks: `0.027 s`
  - Morphology + connected components + watershed candidates: `0.352 s`
  - Feature extraction (HOG + LBP + histograms + Hu moments): `0.301 s`
  - XGBoost scoring + NMS: `0.004 s`

---

## Visual Outputs & Galleries (T7.3)

All plots and visual galleries are saved under `construction-ppe-images/outputs/`:

- **Dataset & Crops**:
  - `outputs/label_summary.png` & `outputs/label_summary.md` — box counts, size distributions, aspect ratios.
  - `outputs/montage_helmet_pos.jpg`, `outputs/montage_helmet_neg.jpg`, `outputs/montage_vest_pos.jpg`, `outputs/montage_vest_neg.jpg` — 8×8 montages of positive and hard-negative crops.
- **Segmentation Quality**:
  - `outputs/segmentation_overlays/` — 16 validation images with tinted color masks, candidate boxes, and ground-truth boxes (`overlay_recall.csv`).
- **Evaluation Plots**:
  - `outputs/pr_curves.png` — Precision-Recall curves for all 4 models on both classes.
  - `outputs/confusion_matrices.png` — 2×4 grid of test crop confusion matrices.
  - `outputs/model_comparison_f1.png` — grouped bar chart of detection F1 across models.
- **Good & Bad Detection Galleries**:
  - Good detections: `outputs/gallery/helmet_good_montage.jpg`, `outputs/gallery/vest_good_montage.jpg` (plus full-res images in `outputs/gallery/`).
  - Failure cases (FP & FN): `outputs/gallery/helmet_bad_fp_montage.jpg`, `outputs/gallery/helmet_bad_fn_montage.jpg`, `outputs/gallery/vest_bad_fp_montage.jpg`, `outputs/gallery/vest_bad_fn_montage.jpg` (individual images in `outputs/failures/`).
- **End-to-End Inference Sample**:
  - `outputs/inference/*_pred.jpg`, `outputs/inference/detections.csv`, `outputs/inference/runtime.csv`.

---

## Limitations & Possible Classical-CV Improvements (T7.4)

1. **Distant / Tiny Workers (`< 32 px`)**:
   - Wide-angle arena, excavation-pit, and warehouse shots contain workers whose helmets are `10–25 px` wide; resizing to `max_side = 1024` and `3×3` morphological opening erase or merge those blobs (`75.7%` helmet recall on `>=96 px` vs `23.1%` on `<32 px`).
   - *Improvement*: Run segmentation at full resolution (`max_side = 2048`) or tile wide-angle scenes with a coarse-to-fine pyramid, skipping morphological opening for fine-scale proposals.
2. **White & Low-Contrast Helmets**:
   - White helmets against overcast sky, white warehouse racking, or bright mortar bleed into background regions during thresholding, violating area/solidity/dome bounds (`candidate_recall = 57.0%` on helmet vs `79.8%` on vest).
   - *Improvement*: Add an explicit edge-based **circular/elliptical Hough arc detector** or **sliding-window HOG head-top detector** seeded above detected high-vis vests to propose white/gray helmets independent of background brightness.
3. **Dark Caps Above Safety Vests (False Positives)**:
   - A worker wearing a dark baseball cap above a fluorescent vest satisfies both the dark dome filter and the vest-below context feature.
   - *Improvement*: Add specular-highlight and smooth-surface texture features (GLCM contrast / radial gradient symmetry) to separate matte fabric caps from glossy hard hats.
4. **Split / Nested Vest Proposals**:
   - Open-front vests or wide silver reflective tape occasionally produce a single-panel inner proposal alongside the full-torso proposal whose mutual IoU is `< 0.4`, surviving standard NMS.
   - *Improvement*: Replace IoU-only NMS on vests with **Intersection-over-Minimum-Area (IoMin)** suppression (`inter / min(area_a, area_b) > 0.8`) and horizontally merge symmetric left/right vest blobs of the same hue.
