"""Phase 2 (T2.7): save segmentation overlays (colour masks + candidate boxes + GT in magenta) for a sample
of validation-subset images, plus a per-image candidate-recall table."""
import argparse

import cv2
import numpy as np
import pandas as pd

from ppe_common import CLASSES, gt_boxes_by_image, imread, iou_matrix, load_boxes, load_config, load_images_table, path, set_seed
from segmentation import color_masks, generate_candidates, overlay, preprocess


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--subset", default="val", help="val (default) | train | test")
    args = ap.parse_args()
    cfg = load_config()
    set_seed(cfg["seed"])
    split = "testing" if args.subset == "test" else "training"
    imgs = load_images_table(cfg, split)
    imgs = imgs[imgs.subset == args.subset].sample(n=min(args.n, (imgs.subset == args.subset).sum()), random_state=cfg["seed"])
    boxes = load_boxes(cfg, split)
    g = {c: gt_boxes_by_image(boxes, i) for i, c in enumerate(CLASSES)}
    seg = cfg["segmentation"]
    out = path(cfg, "outputs", "segmentation_overlays")
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for im in imgs.image:
        img = imread(path(cfg, "images", split, im))
        proc, scale = preprocess(img, seg)
        masks = color_masks(proc, seg)
        cands = {c: generate_candidates(proc, masks, c, seg) for c in CLASSES}
        gts = {c: g[c].get(im, np.zeros((0, 4))) * scale for c in CLASSES}
        vis = overlay(proc, masks, cands, gts)
        r = dict(image=im)
        for c in CLASSES:
            ious = iou_matrix(gts[c], cands[c])
            best = ious.max(axis=1) if ious.size else np.zeros(len(gts[c]))
            r[f"{c}_gt"] = len(gts[c]); r[f"{c}_hit"] = int((best >= cfg["detection"]["pos_iou"]).sum()); r[f"{c}_cands"] = len(cands[c])
            for b, iou in zip(gts[c], best):
                cv2.putText(vis, f"{c[0]}{iou:.2f}", (int(b[0]), int(b[3]) + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 0, 255), 1)
        rows.append(r)
        cv2.imwrite(str(out / f"{im.rsplit('.', 1)[0]}.jpg"), vis, [cv2.IMWRITE_JPEG_QUALITY, 85])
    df = pd.DataFrame(rows)
    df.to_csv(out / "overlay_recall.csv", index=False)
    print(df.to_string(index=False))
    print(f"saved {len(df)} overlays -> {out}")


if __name__ == "__main__":
    main()
