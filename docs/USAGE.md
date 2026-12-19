# Usage Guide

This guide explains how to run [`ppe_detection_final.ipynb`](../ppe_detection_final.ipynb), test custom photos (from local disk), and customize detector settings.

---

## Running the Notebook

### Google Colab (Fastest)
1. Upload or open [`ppe_detection_final.ipynb`](../ppe_detection_final.ipynb) in Google Colab.
2. Click **Runtime → Run all**. OpenCV and NumPy are pre-installed in Colab.

### Local Environment (Windows PowerShell)
From the repository root:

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

## RF100 evaluation

Run the notebook with internet access. The online metadata provides current labels and temporary links. Only the 125 sampled photos are fetched into RAM. If a link expires, rerun section 5 and then section 6. Saving notebook outputs can embed preview images. Clear the preview outputs first if you want to avoid that.

Section 1 defines the manual settings (`HELMET_HSV`, `VEST_HSV`, `VEST_FILTER`, and `BACKGROUND_DISTANCE`). Edit `region()` in section 2 to change head and torso proportions. To inspect other sampled images in section 7, edit `example_numbers` using positions `1` through `125`.

## Testing your own images

To test only your own pictures without downloading the 125 RF100 photos, run **steps 1–4** and then **step 8** (also run the `matrix`/`score` cell in **step 6** if you want local confusion matrices).

Use a local Python kernel with Tkinter for the file picker dialog (hold `Ctrl` for multiple photos, or click Cancel to skip). Alternatively, set `local_path` to a file path on the machine running Python. These images stay separate from RF100. To score them, copy the printed paths into `local_labels` with `(helmet, vest)` booleans.

The `preview()` display shows:
- The photo with **blue** (head) and **green** (torso) search boxes.
- **Helmet masks**: raw color mask vs. accepted helmet shapes.
- **Vest masks**: raw vest color, cleaned fabric, and detected reflective strips.

