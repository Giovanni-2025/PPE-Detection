# RF100 online evaluation

Source: [RF100 Construction Safety](https://huggingface.co/datasets/Francesco/construction-safety-gsnvb). The Hugging Face rows API supplies current annotations and image links. The notebook reads metadata for all splits (`test`: 10, `train`: 104, `validation`: 11), then requests only those 125 images into memory. It uses no training, pretrained models or automatic threshold tuning.

Only photos labeled for both items qualify. If any worker has the item, the image is positive. Otherwise the corresponding explicit negative label is required. The fixed list of IDs preserves the earlier sample (seed 125) of 62 vest-negative and 63 vest-positive photos. Within each group, up to 31 helmet-negative photos were sampled first to include rare negatives. The remaining positions went to helmet-positive photos. This is a selected sample. Image-level accuracy does not measure pixel overlap, per-worker compliance or performance across all RF100 images.

## Confusion Matrix Summary (125 Photos)

| Item | TN | FP | FN | TP | Correct | Accuracy |
|---|---:|---:|---:|---:|---:|---:|
| Helmet | 11 | 3 | 69 | 42 | 53/125 | 42.4% |
| Vest (`central_or_color`) | 36 | 26 | 21 | 42 | 78/125 | 62.4% |

## Vest Rule Comparison (125 Photos)

| Rule | Correct | Accuracy |
|---|---:|---:|
| **`central_or_color`** *(active)* | **78/125** | **62.4%** |
| `strong_color` | 79/125 | 63.2% |
| `original` | 76/125 | 60.8% |
| `color_only` | 76/125 | 60.8% |
| `central_strip` | 76/125 | 60.8% |
| `gap_or_color` | 76/125 | 60.8% |
| `strip_only` | 75/125 | 60.0% |
| `color_and_strip` | 75/125 | 60.0% |
| `strip_in_gap` | 69/125 | 55.2% |
