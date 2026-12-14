"""PPEDetector: image -> segmentation -> candidates -> features -> classifier -> threshold -> NMS."""
import json
import time

import joblib
import numpy as np

from features import boxes_features
from ppe_common import CLASSES, nms, path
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

