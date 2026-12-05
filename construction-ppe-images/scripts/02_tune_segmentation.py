"""Phase 2 (T2.6): tune segmentation parameters on the VALIDATION subset of the training split only.

Objective per class: maximise candidate recall (fraction of GT boxes covered by a candidate with
IoU >= detection.pos_iou) while keeping the mean number of candidates per image within a budget.
Coordinate-descent over a small grid (one parameter at a time, starting from config.yaml).
Writes the chosen values to tuned.yaml and the full log to outputs/segmentation_tuning.csv.
"""
import argparse
import time

import numpy as np
import pandas as pd
import yaml
from joblib import Parallel, delayed

from ppe_common import (CLASSES, TUNED_PATH, copy_cfg, gt_boxes_by_image, iou_matrix, load_boxes, load_config,
                        load_images_table, path, set_seed, imread)
from segmentation import color_masks, generate_candidates, preprocess

GRID = {
    "helmet": {
        "close_kernels": [[3], [3, 9], [3, 9, 17], [5, 13], [5, 13, 25]],
        "box_pad": [0.0, 0.12, 0.2, [0.0, 0.2], [0.05, 0.25]],
        "min_solidity": [0.45, 0.55, 0.7],
        "max_candidates": [120, 200],
        "watershed.enabled": [False, True],
        "bands.black.enabled": [False, True],
    },
    "vest": {
        "close_kernels": [[5], [5, 15], [5, 15, 31], [9, 25], [5, 15, 31, 51], [9, 21, 41, 61]],
        "box_pad": [0.0, 0.05, 0.1, [0.0, 0.12]],
        "min_solidity": [0.25, 0.35, 0.5],
        "watershed.enabled": [False, True],
    },
    "global": {"lab_mode": ["none", "or", "and"]},
}


def _set(d, dotted, v):
    ks = dotted.split(".")
    for k in ks[:-1]:
        d = d[k]
    d[ks[-1]] = v


def _eval_image(img_path, seg, gts, pos_iou):
    img = imread(img_path)
    proc, scale = preprocess(img, seg)
    masks = color_masks(proc, seg)
    res = {}
    for c in CLASSES:
        b = generate_candidates(proc, masks, c, seg) / scale
        gt = gts.get(c, np.zeros((0, 4)))
        hit = (iou_matrix(gt, b).max(axis=1) >= pos_iou).sum() if len(gt) and len(b) else 0
        res[c] = (len(gt), int(hit), len(b))
    return res


def evaluate(cfg, imgs, gts, n_jobs):
    seg = cfg["segmentation"]
    t = time.time()
    out = Parallel(n_jobs=n_jobs)(delayed(_eval_image)(p, seg, g, cfg["detection"]["pos_iou"]) for p, g in zip(imgs, gts))
    dt = (time.time() - t) / max(1, len(imgs))
    r = {}
    for c in CLASSES:
        ngt = sum(o[c][0] for o in out)
        hit = sum(o[c][1] for o in out)
        nc = np.mean([o[c][2] for o in out])
        r[c] = dict(recall=hit / max(1, ngt), cands=nc, n_gt=ngt)
    r["sec_per_img"] = dt
    return r


def score(r, c, budget):
    # recall with a soft penalty once the candidate budget is exceeded
    return r[c]["recall"] - 0.002 * max(0.0, r[c]["cands"] - budget)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-images", type=int, default=80, help="validation images used for tuning")
    ap.add_argument("--budget", type=float, default=100, help="target mean candidates / image / class")
    args = ap.parse_args()

    base = load_config(use_tuned=False)
    set_seed(base["seed"])
    imgs = load_images_table(base, "training")
    imgs = imgs[imgs.subset == "val"].sample(frac=1.0, random_state=base["seed"]).head(args.n_images)
    boxes = load_boxes(base, "training")
    g = {c: gt_boxes_by_image(boxes, i) for i, c in enumerate(CLASSES)}
    gts = [{c: g[c].get(im, np.zeros((0, 4))) for c in CLASSES} for im in imgs.image]
    paths = [path(base, "images", "training", im) for im in imgs.image]
    n_jobs = base["data"]["n_jobs"]

    cfg = copy_cfg(base)
    log = []
    cur = evaluate(cfg, paths, gts, n_jobs)
    log.append(dict(step="baseline", param="-", value="-", **{f"{c}_{k}": cur[c][k] for c in CLASSES for k in ("recall", "cands")}, sec_per_img=cur["sec_per_img"]))
    print("baseline", {c: (round(cur[c]["recall"], 3), round(cur[c]["cands"], 1)) for c in CLASSES}, f"{cur['sec_per_img']:.2f}s/img")

    def joint(r):
        return sum(score(r, c, args.budget) for c in CLASSES)

    tuned = {}
    for group, params in [("global", GRID["global"]), ("helmet", GRID["helmet"]), ("vest", GRID["vest"])]:
        for p, values in params.items():
            best_v, best_r = None, cur
            best_s = joint(cur) if group == "global" else score(cur, group, args.budget)
            for v in values:
                trial = copy_cfg(cfg)
                key = p if group == "global" else f"{group}.{p}"
                _set(trial["segmentation"], key, v)
                r = evaluate(trial, paths, gts, n_jobs)
                s = joint(r) if group == "global" else score(r, group, args.budget)
                log.append(dict(step=group, param=p, value=str(v), **{f"{c}_{k}": r[c][k] for c in CLASSES for k in ("recall", "cands")}, sec_per_img=r["sec_per_img"], score=s))
                print(f"  {group}.{p}={v}: " + ", ".join(f"{c} R={r[c]['recall']:.3f} N={r[c]['cands']:.1f}" for c in CLASSES) + f"  score={s:.4f}")
                if s > best_s + 1e-9:
                    best_s, best_v, best_r = s, v, r
            if best_v is not None:
                key = p if group == "global" else f"{group}.{p}"
                _set(cfg["segmentation"], key, best_v)
                tuned[key] = best_v
                cur = best_r
                print(f"-> {key} = {best_v}")

    pd.DataFrame(log).to_csv(path(base, "outputs", "segmentation_tuning.csv"), index=False)
    nested = {"segmentation": {}}
    for k, v in tuned.items():
        d = nested["segmentation"]
        ks = k.split(".")
        for kk in ks[:-1]:
            d = d.setdefault(kk, {})
        d[ks[-1]] = v
    with open(TUNED_PATH, "w", encoding="utf-8") as f:
        f.write("# Written by scripts/02_tune_segmentation.py (tuned on the validation subset only).\n")
        yaml.safe_dump(nested, f, sort_keys=False)
    print("final", {c: (round(cur[c]["recall"], 3), round(cur[c]["cands"], 1)) for c in CLASSES})
    print(f"tuned params -> {TUNED_PATH}: {tuned}")


if __name__ == "__main__":
    main()
