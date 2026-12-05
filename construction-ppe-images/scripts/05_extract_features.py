"""Phase 3: feature extraction + caching.

For every image of both splits and for each class:
  * GT boxes                        -> source='gt',   label=1
  * segmentation candidates         -> source='cand', label=1 if IoU>=pos_iou, 0 if IoU<neg_iou, else -1 (ignored)
Features are computed by features.box_features (colour hist, shape, Hu, HOG, LBP, edges, position, context).

Outputs
  features/<cls>_<split>.pkl   {'meta': DataFrame, 'X': float32 array, 'names': list}  (all rows, fast cache)
  features/<cls>_<split>.csv   labelled table (label in {0,1}, negatives subsampled to training.neg_ratio)
Column meta.sampled marks the rows of that labelled table (used for training and crop-level evaluation).
"""
import time

import joblib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from features import boxes_features, feature_names
from ppe_common import CLASSES, SPLITS, ensure_dirs, gt_boxes_by_image, imread, iou_matrix, load_boxes, load_config, load_images_table, path, set_seed
from segmentation import color_masks, generate_candidates, preprocess


def _process(cfg, split, im, subset, gts):
    seg = cfg["segmentation"]
    det = cfg["detection"]
    img = imread(path(cfg, "images", split, im))
    proc, scale = preprocess(img, seg)
    masks = color_masks(proc, seg)
    out = {}
    for c in CLASSES:
        gt = gts[c]
        cand = generate_candidates(proc, masks, c, seg) / scale
        boxes = np.vstack([gt.reshape(-1, 4), cand.reshape(-1, 4)])
        src = ["gt"] * len(gt) + ["cand"] * len(cand)
        iou = iou_matrix(boxes, gt).max(axis=1) if len(gt) else np.zeros(len(boxes))
        label = np.where(iou >= det["pos_iou"], 1, np.where(iou < det["neg_iou"], 0, -1))
        label[: len(gt)] = 1
        X = boxes_features(proc, masks, boxes * scale, c, seg)
        meta = pd.DataFrame(dict(image=im, subset=subset, source=src, x1=boxes[:, 0], y1=boxes[:, 1], x2=boxes[:, 2], y2=boxes[:, 3], iou=iou, label=label))
        out[c] = (meta, X)
    return out


def main():
    cfg = load_config()
    set_seed(cfg["seed"])
    ensure_dirs(cfg)
    ratio = cfg["training"]["neg_ratio"]
    stats = []
    for split in SPLITS:
        t = time.time()
        imgs = load_images_table(cfg, split)
        boxes = load_boxes(cfg, split)
        g = {c: gt_boxes_by_image(boxes, i) for i, c in enumerate(CLASSES)}
        res = Parallel(n_jobs=cfg["data"]["n_jobs"], batch_size=4)(
            delayed(_process)(cfg, split, r.image, r.subset, {c: g[c].get(r.image, np.zeros((0, 4))) for c in CLASSES})
            for r in imgs.itertuples())
        print(f"{split}: {len(imgs)} images in {time.time() - t:.1f}s")
        for c in CLASSES:
            meta = pd.concat([r[c][0] for r in res], ignore_index=True)
            X = np.vstack([r[c][1] for r in res]).astype(np.float32)
            names = feature_names(c, cfg["segmentation"])
            # sampled labelled table: all positives + negatives subsampled to ratio:1
            rng = np.random.default_rng(cfg["seed"])
            meta["sampled"] = False
            pos = np.where(meta.label == 1)[0]
            neg = np.where(meta.label == 0)[0]
            neg_s = rng.choice(neg, size=min(len(neg), int(ratio * len(pos))), replace=False)
            meta.loc[np.concatenate([pos, neg_s]), "sampled"] = True
            joblib.dump(dict(meta=meta, X=X, names=names), path(cfg, "features", f"{c}_{split}.pkl"), compress=3)
            tab = pd.concat([meta[meta.sampled].reset_index(drop=True), pd.DataFrame(X[meta.sampled.to_numpy()], columns=names)], axis=1)
            tab.to_csv(path(cfg, "features", f"{c}_{split}.csv"), index=False, float_format="%.5g")
            cm = meta[meta.source == "cand"]
            n_gt = int((meta.source == "gt").sum())
            # candidate recall: GT boxes covered by >=1 candidate with IoU >= pos_iou
            gtb = boxes[boxes["class"] == CLASSES.index(c)]
            gtb = gtb[gtb.image.isin(imgs.image)]
            covered = 0
            for im, gg in gtb.groupby("image"):
                cb = cm[cm.image == im][["x1", "y1", "x2", "y2"]].to_numpy()
                if len(cb):
                    covered += int((iou_matrix(gg[["x1", "y1", "x2", "y2"]].to_numpy(), cb).max(axis=1) >= cfg["detection"]["pos_iou"]).sum())
            st = dict(split=split, cls=c, gt_boxes=n_gt, candidates=len(cm), cands_per_image=len(cm) / len(imgs),
                      cand_pos=int((cm.label == 1).sum()), cand_neg=int((cm.label == 0).sum()), cand_ignored=int((cm.label == -1).sum()),
                      candidate_recall=covered / max(1, n_gt), sampled_pos=len(pos), sampled_neg=len(neg_s),
                      neg_pos_ratio=round(len(neg_s) / max(1, len(pos)), 2), n_features=X.shape[1])
            stats.append(st)
            print(st)
    pd.DataFrame(stats).to_csv(path(cfg, "outputs", "features_summary.csv"), index=False)


if __name__ == "__main__":
    main()
