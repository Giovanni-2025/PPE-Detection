"""Detection-level evaluation helpers (NMS + IoU matching + P/R/F1/AP), shared by training and evaluation."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ppe_common import average_precision, match_detections, nms


def detections_with_flags(meta: pd.DataFrame, scores: np.ndarray, gt_by_image: dict, images, nms_iou: float, match_iou: float,
                          min_score: float = 0.0):
    """Run per-image NMS over candidate boxes, match against GT.

    Because greedy NMS and greedy score-ordered matching are both processed in descending score order,
    the TP/FP flag of each kept detection is valid for ANY score threshold >= min_score.
    Returns DataFrame of kept detections (image, x1..y2, score, tp) and total #GT."""
    meta = meta.reset_index(drop=True)
    rows = []
    n_gt = 0
    by_img = {im: idx for im, idx in meta.groupby("image").indices.items()}
    for im in images:
        gt = gt_by_image.get(im, np.zeros((0, 4)))
        n_gt += len(gt)
        idx = by_img.get(im)
        if idx is None or len(idx) == 0:
            continue
        idx = idx[scores[idx] >= min_score]
        if len(idx) == 0:
            continue
        b = meta.loc[idx, ["x1", "y1", "x2", "y2"]].to_numpy(float)
        s = scores[idx]
        keep = nms(b, s, nms_iou)
        b, s = b[keep], s[keep]
        tp, _ = match_detections(b, s, gt, match_iou)
        for bb, ss, t in zip(b, s, tp):
            rows.append((im, *bb, ss, bool(t)))
    det = pd.DataFrame(rows, columns=["image", "x1", "y1", "x2", "y2", "score", "tp"])
    return det, n_gt


def metrics_at(det: pd.DataFrame, n_gt: int, thr: float) -> dict:
    d = det[det.score >= thr]
    tp = int(d.tp.sum())
    fp = int(len(d) - tp)
    fn = int(n_gt - tp)
    p = tp / max(tp + fp, 1)
    r = tp / max(n_gt, 1)
    f1 = 2 * p * r / max(p + r, 1e-9)
    ap, _, _ = average_precision(det.score.to_numpy(), det.tp.to_numpy(), n_gt)
    return dict(threshold=thr, TP=tp, FP=fp, FN=fn, precision=p, recall=r, f1=f1, AP=ap)


def best_threshold(det: pd.DataFrame, n_gt: int, grid=None) -> dict:
    grid = np.round(np.arange(0.05, 0.96, 0.025), 3) if grid is None else grid
    res = [metrics_at(det, n_gt, t) for t in grid]
    return max(res, key=lambda m: (m["f1"], m["threshold"]))
