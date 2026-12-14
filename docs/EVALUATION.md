# Evaluation & Benchmarks

This document summarizes how the vest false-alert filter in [`ppe_detection_final.ipynb`](../ppe_detection_final.ipynb) was selected and validated, and how to reproduce the holdout test.

---

## 1. Vest Filter Selection (136 Photos)

### Protocol
- **Dataset**: 96 original benchmark photos + 40 vest photos from the prior experiment (`136` total).
- **Qualification Criteria**:
  1. Strictly fewer vest false alerts than `original` (`< 37`).
  2. Lose at most 6 correct vest detections relative to `original` (`missed <= 28`).
- **Selection Criterion**: Highest total correct predictions among qualifying rules, breaking ties by fewer false alerts.

### Results

| Filter | False alerts | Missed vests | Correct | Qualifies? |
| --- | ---: | ---: | ---: | :---: |
| `original` *(baseline)* | 37 | 22 | 77/136 | — |
| `strip_only` | 29 | 33 | 74/136 | No (`+11` missed) |
| `color_only` | 26 | 31 | 79/136 | No (`+9` missed) |
| `color_and_strip` | 18 | 42 | 76/136 | No (`+20` missed) |
| `central_strip` | 22 | 38 | 76/136 | No (`+16` missed) |
| `strong_color` | 24 | 36 | 76/136 | No (`+14` missed) |
| **`central_or_color`** *(selected)* | **29** | **25** | **82/136** | **Yes** |
| `strip_in_gap` | 16 | 48 | 72/136 | No (`+26` missed) |
| `gap_or_color` | 28 | 29 | 79/136 | No (`+7` missed) |

`central_or_color` cut false alerts from **37 → 29** while increasing total accuracy from **77/136 → 82/136** (`+5` net correct).

---

## 2. Fresh-Photo Holdout Check (60 Photos)

### Protocol
- **Source**: [RF100 Construction Safety dataset (`Francesco/construction-safety-gsnvb`)](https://huggingface.co/datasets/Francesco/construction-safety-gsnvb) via the Hugging Face Datasets Server API.
- **Composition**: 60 photos (`30` vest, `30` no-vest) featuring one centered annotated person.
- **Leakage Prevention**: Previously listed image IDs were excluded and candidates were screened against the 136 selection photos for near-duplicates using rotation-aware image hashes.
- **Identity Verification**: `check_fresh()` checks each fetched row's `image_id` against the locked `SAMPLES` list (`[row_idx, image_id, label]`) and raises a `ValueError` if upstream dataset indexing changes.

### Results

| Rule | False alerts | Missed vests | Correct |
| --- | ---: | ---: | ---: |
| Previous (`original`) | 12/30 | 8/30 | 40/60 (66.7%) |
| **Updated (`central_or_color`)** | **11/30** | **8/30** | **41/60 (68.3%)** |

---

## 3. Reproducing the Holdout Benchmark

1. Open [`ppe_detection_final.ipynb`](../ppe_detection_final.ipynb) in Google Colab or Jupyter.
2. Run all cells from the top.
3. In the final code cell, change:
   ```python
   RUN_FRESH_TEST = True
   ```
4. Re-run the final cell. It fetches the 60 holdout photos using a 6-worker thread pool (with automatic backoff on HTTP 429) and prints side-by-side results for `original` and `central_or_color`.

---

## 4. Known Scope & Limitations

- **Single-person framing**: Search regions assume a roughly centered subject; crowded wide-angle scenes with multiple small workers are outside the intended single-subject ROI layout.
- **Color & lighting sensitivity**: HSV color bands and luminance equalization handle moderate lighting shifts, but extreme color casts, heavy occlusion, or non-standard PPE colors (e.g., matte dark helmets) can reduce recall.
- **Network dependency for preview/benchmark cells**: The core `detect(image)` function is 100% offline, while the preview cell (`IMAGE_URL`) and `check_fresh()` download images from Hugging Face.
