"""Phase 6: end-to-end inference.

image -> preprocess -> colour segmentation -> candidate boxes -> features -> classifier (best model per class)
      -> threshold (tuned on validation) -> NMS -> annotated image + detections CSV + runtime per image.

Usage
  python 08_infer.py                       # random sample of testing images -> outputs/inference/
  python 08_infer.py --input some.jpg      # a single image
  python 08_infer.py --input some_folder --out results_dir --model xgb --threshold 0.4
"""
import argparse
import json
import time
from pathlib import Path

import cv2
import joblib
import numpy as np
import pandas as pd

from features import boxes_features
from ppe_common import CLASSES, COLORS, draw_box, imread, load_config, load_images_table, nms, path, set_seed
from segmentation import color_masks, generate_candidates, preprocess

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


class PPEDetector:
    def __init__(self, cfg, model=None, threshold=None):
        self.cfg = cfg
        self.seg = cfg["segmentation"]
        summary = json.loads(path(cfg, "models", "model_summary.json").read_text())
        self.models, self.thr, self.names = {}, {}, {}
        for c in CLASSES:
            name = model or summary[c]["best_model"]
            self.models[c] = joblib.load(path(cfg, "models", f"{c}_{name}.pkl"))
            self.thr[c] = threshold if threshold is not None else summary[c][name]["threshold"]
            self.names[c] = name

    def __call__(self, img):
        t0 = time.perf_counter()
        proc, scale = preprocess(img, self.seg)
        masks = color_masks(proc, self.seg)
        t1 = time.perf_counter()
        dets = []
        timing = {"segmentation": t1 - t0, "candidates": 0.0, "features": 0.0, "classify_nms": 0.0}
        for c in CLASSES:
            a = time.perf_counter()
            cand = generate_candidates(proc, masks, c, self.seg)
            b = time.perf_counter()
            X = boxes_features(proc, masks, cand, c, self.seg)
            d = time.perf_counter()
            if len(cand):
                s = self.models[c].predict_proba(X)[:, 1]
                keep = np.where(s >= self.thr[c])[0]
                k2 = nms(cand[keep], s[keep], self.cfg["detection"]["nms_iou"])
                for i in keep[k2]:
                    dets.append(dict(cls=c, score=float(s[i]), x1=cand[i, 0] / scale, y1=cand[i, 1] / scale, x2=cand[i, 2] / scale, y2=cand[i, 3] / scale))
            e = time.perf_counter()
            timing["candidates"] += b - a; timing["features"] += d - b; timing["classify_nms"] += e - d
        timing["total"] = time.perf_counter() - t0
        return dets, timing


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=None, help="image file or folder (default: sample of testing images)")
    ap.add_argument("--out", default=None, help="output folder (default outputs/inference)")
    ap.add_argument("--n", type=int, default=12, help="number of testing images when --input is not given")
    ap.add_argument("--model", default=None, choices=[None, "rf", "xgb", "knn", "mlp"], help="override best model")
    ap.add_argument("--threshold", type=float, default=None, help="override tuned score threshold")
    args = ap.parse_args()
    cfg = load_config()
    set_seed(cfg["seed"])
    if args.input:
        p = Path(args.input)
        files = sorted(f for f in p.iterdir() if f.suffix.lower() in IMG_EXT) if p.is_dir() else [p]
    else:
        imgs = load_images_table(cfg, "testing").sample(n=args.n, random_state=cfg["seed"])
        files = [path(cfg, "images", "testing", im) for im in imgs.image]
    out = Path(args.out) if args.out else path(cfg, "outputs", "inference")
    out.mkdir(parents=True, exist_ok=True)

    det = PPEDetector(cfg, args.model, args.threshold)
    print(f"models: {det.names}, thresholds: {det.thr}")
    det(imread(files[0]))  # warm-up (lazy imports / thread pools) so runtime numbers are fair
    rows, times = [], []
    for f in files:
        img = imread(f)
        dets, tm = det(img)
        times.append(dict(image=f.name, h=img.shape[0], w=img.shape[1], n_det=len(dets), **{k: round(v, 4) for k, v in tm.items()}))
        vis = img.copy()
        t = max(2, img.shape[1] // 600)
        for d in dets:
            draw_box(vis, (d["x1"], d["y1"], d["x2"], d["y2"]), COLORS[d["cls"]], f"{d['cls']} {d['score']:.2f}", t)
            rows.append(dict(image=f.name, **d))
        cv2.imwrite(str(out / f"{f.stem}_pred.jpg"), vis, [cv2.IMWRITE_JPEG_QUALITY, 85])
        print(f"{f.name}: {len(dets)} detections ({sum(d['cls'] == 'helmet' for d in dets)} helmet, "
              f"{sum(d['cls'] == 'vest' for d in dets)} vest) in {tm['total'] * 1000:.0f} ms")
    pd.DataFrame(rows, columns=["image", "cls", "score", "x1", "y1", "x2", "y2"]).to_csv(out / "detections.csv", index=False)
    tdf = pd.DataFrame(times)
    tdf.to_csv(out / "runtime.csv", index=False)
    print("mean runtime per image (s):", tdf[["segmentation", "candidates", "features", "classify_nms", "total"]].mean().round(3).to_dict())
    print(f"annotated images -> {out}")


if __name__ == "__main__":
    main()
