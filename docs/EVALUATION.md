# RF100 online evaluation

Source: [RF100 Construction Safety](https://huggingface.co/datasets/Francesco/construction-safety-gsnvb). The Hugging Face rows API supplies current annotations and image links. The notebook reads metadata for all splits, then requests only 125 images. It uses no training, pretrained models or automatic threshold tuning.

Only photos labeled for both items qualify. If any worker has the item, the image is positive. Otherwise the corresponding explicit negative label is required. The fixed list of IDs preserves the earlier sample (seed 125) of 62 vest-negative and 63 vest-positive photos. Within each group, up to 31 helmet-negative photos were sampled first to include rare negatives. The remaining positions went to helmet-positive photos. This is a selected sample. Image-level accuracy does not measure pixel overlap, per-worker compliance or performance across all RF100 images.

| Item | TN | FP | FN | TP | Accuracy |
|---|---:|---:|---:|---:|---:|
| helmet | 11 | 3 | 69 | 42 | 42.4% |
| vest | 36 | 26 | 21 | 42 | 62.4% |
