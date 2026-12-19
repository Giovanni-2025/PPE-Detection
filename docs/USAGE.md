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

The manual settings cell defines the HSV ranges. Edit `region` to change head and torso proportions. To inspect other sampled images, edit `example_numbers` using positions 1 through 125. The optional PC picker runs after evaluation.

## Testing your own images

Use a local Python kernel with Tkinter. The picker runs after the evaluation. Select one or more photos or cancel to skip. Alternatively, set `local_path` to a file on the machine running Python. These images stay separate from RF100. To score them, fill in `local_labels` using the actual helmet and vest values.

The preview shows the two search regions, raw and filtered helmet masks, and raw vest color, cleaned fabric and reflective strips. The vest decision combines the cleaned regions with the strip checks.

