"""Phase 1 (T1.3-T1.5): extract positive crops and hard-negative crops, save montages.

Positives : every GT helmet / vest box (with a padding margin)              -> crops/<cls>_pos
Negatives : (a) segmentation candidates with IoU < 0.3 to every GT box of that class (colour look-alikes)
            (b) person sub-regions (e.g. torso/legs for helmet, head/legs for vest) with IoU < 0.3
            ratio neg:pos = crops.neg_ratio                                  -> crops/<cls>_neg
File names: <split>_<image-stem>_<k>.jpg
"""
import zlib

import cv2
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from ppe_common import (CLASSES, SPLITS, ensure_dirs, gt_boxes_by_image, imread, iou_matrix, load_boxes, load_config,
                        load_images_table, montage, pad_box, path, set_seed)
from segmentation import analyze

MAX_SIDE = 256


def _person_regions(pb, cls):
    """Sub-boxes of a person box that should NOT contain the target class (approximate)."""
    x1, y1, x2, y2 = pb
    w, h = x2 - x1, y2 - y1
    if cls == "helmet":  # torso and legs
        return [(x1, y1 + 0.3 * h, x2, y1 + 0.6 * h), (x1, y1 + 0.6 * h, x2, y2), (x1 + 0.2 * w, y1 + 0.15 * h, x2 - 0.2 * w, y1 + 0.35 * h)]
    return [(x1, y1, x2, y1 + 0.2 * h), (x1, y1 + 0.6 * h, x2, y2)]  # vest: head and legs


def _save(img, box, pad, fpath):
    H, W = img.shape[:2]
    x1, y1, x2, y2 = [int(round(v)) for v in pad_box(box, pad, W, H)]
    if x2 - x1 < 2 or y2 - y1 < 2:
        return False
    c = img[y1:y2, x1:x2]
    s = min(1.0, MAX_SIDE / max(c.shape[:2]))
    if s < 1:
        c = cv2.resize(c, (int(c.shape[1] * s), int(c.shape[0] * s)), interpolation=cv2.INTER_AREA)
    return cv2.imwrite(str(fpath), c, [cv2.IMWRITE_JPEG_QUALITY, 90])


def _process(cfg, split, im, gts, persons):
    rng = np.random.default_rng(cfg["seed"] + zlib.crc32(im.encode()))
    img = imread(path(cfg, "images", split, im))
    _, _, _, cands = analyze(img, cfg["segmentation"])
    stem = im.rsplit(".", 1)[0]
    pad, ratio, thr = cfg["crops"]["pad"], cfg["crops"]["neg_ratio"], cfg["crops"]["neg_iou_max"]
    counts = {}
    for c in CLASSES:
        gt = gts[c]
        npos = 0
        for k, b in enumerate(gt):
            npos += _save(img, b, pad, path(cfg, "crops", f"{c}_pos", f"{split}_{stem}_{k}.jpg"))
        # hard negatives
        cb = cands[c]
        cneg = cb[(iou_matrix(cb, gt).max(axis=1) < thr)] if len(gt) else cb
        pr = np.array([r for p in persons for r in _person_regions(p, c)]).reshape(-1, 4)
        pneg = pr[(iou_matrix(pr, gt).max(axis=1) < thr)] if len(gt) and len(pr) else pr
        want = int(np.ceil(ratio * max(len(gt), 1)))
        n_c = min(len(cneg), int(np.ceil(want / 2)) if len(pneg) else want)
        n_p = min(len(pneg), want - n_c)
        n_c = min(len(cneg), want - n_p)
        sel = [("seg", b) for b in cneg[rng.permutation(len(cneg))[:n_c]]] + [("person", b) for b in pneg[rng.permutation(len(pneg))[:n_p]]]
        nneg = 0
        for k, (src, b) in enumerate(sel):
            nneg += _save(img, b, 0.0, path(cfg, "crops", f"{c}_neg", f"{split}_{stem}_{src}{k}.jpg"))
        counts[c] = (npos, nneg)
    return counts


def main():
    cfg = load_config()
    set_seed(cfg["seed"])
    ensure_dirs(cfg)
    rows = []
    for split in SPLITS:
        imgs = load_images_table(cfg, split)
        boxes = load_boxes(cfg, split)
        g = {c: gt_boxes_by_image(boxes, i) for i, c in enumerate(CLASSES)}
        pers = pd.read_csv(path(cfg, "labels", split, "persons.csv"))
        pg = {im: d[["x1", "y1", "x2", "y2"]].to_numpy(float) for im, d in pers.groupby("image")}
        res = Parallel(n_jobs=cfg["data"]["n_jobs"])(
            delayed(_process)(cfg, split, im, {c: g[c].get(im, np.zeros((0, 4))) for c in CLASSES}, pg.get(im, np.zeros((0, 4))))
            for im in imgs.image)
        for c in CLASSES:
            npos = sum(r[c][0] for r in res)
            nneg = sum(r[c][1] for r in res)
            rows.append(dict(split=split, cls=c, positives=npos, negatives=nneg, neg_pos_ratio=round(nneg / max(npos, 1), 2)))
            print(rows[-1])
    out = path(cfg, "outputs")
    pd.DataFrame(rows).to_csv(out / "crops_summary.csv", index=False)

    # T1.5 montages of random crops
    rng = np.random.default_rng(cfg["seed"])
    n = cfg["crops"]["montage_n"]
    for c in CLASSES:
        for kind in ("pos", "neg"):
            files = sorted(path(cfg, "crops", f"{c}_{kind}").glob("*.jpg"))
            pick = [files[i] for i in rng.choice(len(files), size=min(n, len(files)), replace=False)]
            m = montage([imread(p) for p in pick], ncols=8, cell=96)
            cv2.imwrite(str(out / f"montage_{c}_{kind}.jpg"), m)
    print(f"montages -> {out}")


if __name__ == "__main__":
    main()
