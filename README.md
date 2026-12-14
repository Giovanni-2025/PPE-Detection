# PPE Detection (OpenCV & NumPy)

Classical computer vision pipeline for detecting **safety helmets** and **high-visibility vests** using only **OpenCV** and **NumPy** — no deep learning or trained ML models required.

All detection logic, preview visualization, and benchmark evaluation live in a single self-contained notebook: [`ppe_detection_final.ipynb`](ppe_detection_final.ipynb).

---

## Project Layout

```text
PPE-Detection/
├── ppe_detection_final.ipynb   # Main PPE detection notebook (helmet + vest)
├── requirements.txt            # Python dependencies for running locally
├── README.md                   # Project overview and quick start
├── .gitignore                  # Git ignore rules for local environments & checkpoints
└── docs/
    ├── ARCHITECTURE.md         # Algorithm & OpenCV/NumPy pipeline reference
    ├── EVALUATION.md           # Benchmark protocol, filter selection & holdout results
    └── USAGE.md                # Running locally/Colab, custom images & troubleshooting
```

### Documentation
- **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)** — Detailed breakdown of foreground estimation, search regions, helmet edge/shape verification, reflective-strip detection, and vest filter modes.
- **[docs/USAGE.md](docs/USAGE.md)** — How to run in Google Colab or locally, test local images or URLs, interpret outputs, and tune modes.
- **[docs/EVALUATION.md](docs/EVALUATION.md)** — Filter-selection methodology (`136` photos), fresh-photo holdout protocol (`60` photos), reproduction steps, and limitations.

---

## How It Works

1. **Foreground & Search Regions**:
   - Estimates the background color from border pixels on plain backgrounds using Otsu thresholding (`foreground_on_plain_background`).
   - Defines head and torso search boxes (`search_regions`) relative to the detected foreground (or full image fallback).
2. **Helmet Detection (`HELMET_MODE = "equalize_smooth"`)**:
   - Applies YCrCb luminance histogram equalization (55% original / 45% equalized) followed by `3×3` Gaussian smoothing (`preprocess`).
   - Segments candidate helmet colors in HSV (white via adaptive Otsu value thresholding, yellow, blue, and red), cleans masks morphologically, and filters contours by area share, aspect ratio, position, extent, circularity, and Canny edge alignment (`helmet_candidate`).
3. **Vest Detection (`VEST_FILTER = "central_or_color"`)**:
   - Applies a `5×5` median filter and HSV segmentation for high-visibility fabric and pale/bright regions.
   - Detects elongated reflective strips near vest-colored fabric using directional morphological opening (`reflective_strips`).
   - Reduces false alerts with the `central_or_color` rule (`filter_vest`): a detection passes if a reflective strip reaches the central torso box, or if the vest color mask still qualifies after `7×7` morphological opening.

---

## How to Run

### Option 1: Google Colab
1. Open `ppe_detection_final.ipynb` in Google Colab.
2. Run the cells from top to bottom.
3. Replace `IMAGE_URL` in the preview cell to test another photo.
4. Set `RUN_FRESH_TEST = True` in the final cell to rerun the 60-photo holdout comparison.

### Option 2: Locally
From the repository root:

```powershell
# Activate virtual environment (or create one with: python -m venv .venv)
.\.venv\Scripts\Activate.ps1

# Install dependencies
pip install -r requirements.txt

# Launch Jupyter
jupyter notebook ppe_detection_final.ipynb
```

---

## Evaluation Results

### Vest Filter Selection (136 Photos)

Compared the original vest rule and eight variants across 96 original photos plus 40 vest photos. Qualifying rules had to reduce false alerts while losing at most 6 correct vest detections.

| Filter | False alerts | Missed vests | Correct |
| --- | ---: | ---: | ---: |
| `original` | 37 | 22 | 77/136 |
| `strip_only` | 29 | 33 | 74/136 |
| `color_only` | 26 | 31 | 79/136 |
| `color_and_strip` | 18 | 42 | 76/136 |
| `central_strip` | 22 | 38 | 76/136 |
| `strong_color` | 24 | 36 | 76/136 |
| **`central_or_color`** *(selected)* | **29** | **25** | **82/136** |
| `strip_in_gap` | 16 | 48 | 72/136 |
| `gap_or_color` | 28 | 29 | 79/136 |

### Fresh-Photo Holdout Check (60 Photos)

Evaluated on 30 vest and 30 no-vest centered-person photos from the [RF100 Construction Safety dataset](https://huggingface.co/datasets/Francesco/construction-safety-gsnvb), screened for near-duplicates against the selection set.

| Rule | False alerts | Missed vests | Correct |
| --- | ---: | ---: | ---: |
| Previous (`original`) | 12/30 | 8/30 | 40/60 |
| **Updated (`central_or_color`)** | **11/30** | **8/30** | **41/60** |
