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
    ├── EVALUATION.md           # RF100 evaluation and scoring
    └── USAGE.md                # Running locally/Colab, custom images & troubleshooting
```

### Documentation
- **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)** — Detailed breakdown of foreground estimation, search regions, helmet edge/shape verification, reflective-strip detection, and vest filter modes.
- **[docs/USAGE.md](docs/USAGE.md)** — How to run in Google Colab or locally, test local images, interpret outputs, and adjust the color thresholds.
- **[docs/EVALUATION.md](docs/EVALUATION.md)** — RF100 sampling, confusion matrices and limitations.

---

## How It Works

1. **Foreground & Search Regions**:
   - Estimates the background color from border pixels on plain backgrounds using a fixed distance threshold of 36 (`foreground`).
   - Defines head and torso search boxes (`region`) relative to the detected foreground (or full image fallback).
2. **Helmet Detection (`find_helmet`)**:
   - Applies YCrCb luminance histogram equalization (55% original / 45% equalized) followed by `3×3` Gaussian smoothing (`find_helmet`).
   - Segments candidate helmet colors in HSV (white with a fixed value floor of 137, yellow, blue, and red), cleans masks morphologically, and filters contours by area share, aspect ratio, position, extent, circularity, and Canny edge alignment (`helmet_candidate`).
3. **Vest Detection (`VEST_FILTER = "central_or_color"`)**:
   - Applies a `5×5` median filter and HSV segmentation for high-visibility fabric and pale/bright regions.
   - Detects elongated reflective strips near vest-colored fabric using directional morphological opening (`reflective_strips`).
   - Reduces false alerts with the `central_or_color` rule (`vest_rules`): a detection passes if a reflective strip reaches the central torso box, or if the vest color mask still qualifies after `7×7` morphological opening.

---

## How to Run

### Option 1: Google Colab
1. Open `ppe_detection_final.ipynb` in Google Colab.
2. Run the cells from top to bottom.
3. Change `example_numbers` to preview other RF100 test photos. The desktop picker requires a local kernel.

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

## RF100 online evaluation

Run the notebook with internet access. It requests 125 images (`test`: 10, `train`: 104, `validation`: 11) from [RF100 Construction Safety](https://huggingface.co/datasets/Francesco/construction-safety-gsnvb) into memory and applies the same manual thresholds and OpenCV filters to each one. It saves no archive, image folder or CSV. The three preview examples in step 7 come from the same 125 photos. To test only your own local pictures, run steps 1–4 and then step 8.

- **Helmet accuracy**: `53/125` (`42.4%`)
- **Vest accuracy (`central_or_color`)**: `78/125` (`62.4%`)

See [docs/EVALUATION.md](docs/EVALUATION.md) for full confusion matrices, all nine vest rules, and limitations.
