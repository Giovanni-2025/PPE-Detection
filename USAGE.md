# Usage Guide

This guide explains how to run [`ppe_detection_final.ipynb`](ppe_detection_final.ipynb), test custom photos (from URLs or local disk), and customize detector settings.

---

## Running the Notebook

### Google Colab (Fastest)
1. Upload or open [`ppe_detection_final.ipynb`](ppe_detection_final.ipynb) in Google Colab.
2. Click **Runtime → Run all**. OpenCV and NumPy are pre-installed in Colab.

### Local Environment (Windows PowerShell)
From the repository root (`D:\Projects\PPE-Detection`):

```powershell
# Create a virtual environment (if not already created)
python -m venv .venv

# Activate it
.\.venv\Scripts\Activate.ps1

# Install dependencies
pip install -r requirements.txt

# Open the notebook
jupyter notebook ppe_detection_final.ipynb
```

---

## Testing Your Own Images

### 1. From a URL (Built-in Preview Cell)
In the **Try a linked photo** cell, replace `IMAGE_URL` with any direct image link:

```python
IMAGE_URL = "https://example.com/worker.jpg"
photo = decode(IMAGE_URL)
prediction, boxes, masks = detect(photo)
print("Helmet, vest:", prediction)
```

### 2. From a Local File
Load any local JPEG/PNG with OpenCV and pass it directly to `detect()`:

```python
import cv2

photo = cv2.imread("path/to/worker.jpg")
(helmet, vest), (head_box, torso_box), (helmet_mask, fabric_mask, strip_mask) = detect(photo)
print(f"Helmet: {helmet}, Vest: {vest}")
```

> **Note**: Images must be 3-channel color (BGR) and at least `32 × 32` pixels; otherwise `predict_ppe` raises a `ValueError`.

---

## Understanding the Outputs

`detect(image)` returns a 3-tuple:

1. **`prediction`**: `(helmet: bool, vest: bool)` — final binary detection decisions.
2. **`boxes`**: `(head_box, torso_box)` — `(x1, y1, x2, y2)` pixel coordinates in the original image resolution.
   - In the preview visualization, the head search box is drawn in blue/cyan `(255, 150, 0)` and the torso search box in green `(0, 220, 75)`.
3. **`masks`**: `(helmet_mask, fabric, strips)` — binary masks (in resized ROI coordinates) showing accepted helmet contours, thresholded vest color regions, and detected reflective strips prior to the final vest filter decision.

---

## Customizing Modes

You can experiment with preprocessing and vest filter variants by editing the two constants in the configuration cell:

```python
HELMET_MODE = "equalize_smooth"   # Options: original, gaussian, median, sharpen,
                                  # smooth_equalize, gamma_light, gamma_dark,
                                  # equalize, equalize_smooth

VEST_FILTER = "central_or_color"  # Options: original, strip_only, color_only,
                                  # color_and_strip, central_strip, strong_color,
                                  # central_or_color, strip_in_gap, gap_or_color
```

---

## Troubleshooting

- **`ValueError: Use a color image at least 32 × 32 pixels.`** — Ensure `cv2.imread` found the file (`photo is not None`) and the image is RGB/BGR (3 channels) with width and height `>= 32`.
- **`ValueError: Image could not be decoded.`** — The URL did not return a valid image payload (check for HTML login/redirect pages).
- **HTTP 429 rate-limit errors** — `fetch(url)` automatically retries up to 3 times with backoff (`4s`, `8s`). If Hugging Face still throttles requests during `check_fresh()`, wait a moment and re-run.
