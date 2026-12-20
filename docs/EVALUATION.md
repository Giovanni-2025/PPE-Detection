# RF100 evaluation

Step 5 reads 125 local photos and their labels from one folder, `rf100_photos/`. Dataset source [RF100 Construction Safety](https://huggingface.co/datasets/Francesco/construction-safety-gsnvb).

Only photos labeled for both items qualify. If any worker has the item, the image is positive. Otherwise the corresponding explicit negative label is required. The fixed list of IDs preserves the earlier sample (seed 125) of 62 vest-negative and 63 vest-positive photos. Within each group, up to 31 helmet-negative photos were sampled first to include rare negatives. The remaining positions went to helmet-positive photos. This is a selected sample. Image-level accuracy does not measure pixel overlap, per-worker compliance or performance across all RF100 images.

## Confusion Matrix Summary (125 Photos)

| Item | TN | FP | FN | TP | Correct | Accuracy |
|---|---:|---:|---:|---:|---:|---:|
| Helmet | 11 | 3 | 69 | 42 | 53/125 | 42.4% |
| Vest | 36 | 26 | 21 | 42 | 78/125 | 62.4% |
