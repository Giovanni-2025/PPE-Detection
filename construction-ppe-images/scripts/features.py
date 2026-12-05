"""Hand-crafted features for a candidate box: colour histograms (HSV + Lab), region shape
(area, aspect, extent, solidity, Hu moments), HOG, LBP, Canny edge density, relative position
and context (vest colour below a helmet / helmet colour above a vest)."""
from __future__ import annotations

import cv2
import numpy as np
from skimage.feature import hog, local_binary_pattern

from segmentation import blob_shape

P = 64  # HOG on 64x64: 16px cells, 2x2-cell blocks -> 3x3 blocks * 4 cells * 9 bins = 324 dims


def _hist(ch, bins, rng):
    h = np.histogram(ch, bins=bins, range=rng)[0].astype(np.float32)
    return h / max(h.sum(), 1.0)


def _frac(mask, x1, y1, x2, y2):
    H, W = mask.shape
    x1, y1, x2, y2 = int(max(0, x1)), int(max(0, y1)), int(min(W, x2)), int(min(H, y2))
    if x2 <= x1 or y2 <= y1:
        return 0.0
    return float((mask[y1:y2, x1:x2] > 0).mean())


def feature_names(cls: str, seg: dict) -> list[str]:
    bands = [b for b, v in seg[cls]["bands"].items() if v.get("enabled", True)]
    n = []
    n += [f"h_hist{i}" for i in range(18)] + [f"s_hist{i}" for i in range(8)] + [f"v_hist{i}" for i in range(8)]
    n += [f"L_hist{i}" for i in range(8)] + [f"a_hist{i}" for i in range(8)] + [f"b_hist{i}" for i in range(8)]
    n += [f"{c}_{s}" for c in ("H", "S", "V", "L", "A", "B") for s in ("mean", "std")]
    n += [f"band_{b}" for b in bands]
    n += ["blob_fill", "blob_extent", "blob_solidity", "blob_aspect", "blob_dome"] + [f"hu{i}" for i in range(7)]
    n += ["box_aspect", "box_w_rel", "box_h_rel", "box_logarea_rel", "box_cx_rel", "box_cy_rel"]
    n += [f"hog{i}" for i in range(324)] + [f"lbp{i}" for i in range(10)] + ["edge_density"]
    n += ["ctx_vest_below", "ctx_skin_below", "ctx_helmet_above", "ctx_skin_above", "ctx_white_above"]
    return n


def box_features(proc: np.ndarray, masks: dict, box, cls: str, seg: dict) -> np.ndarray:
    """box in processed-image coordinates (x1,y1,x2,y2)."""
    H, W = proc.shape[:2]
    x1, y1, x2, y2 = box
    x1, y1 = int(np.clip(np.floor(x1), 0, W - 1)), int(np.clip(np.floor(y1), 0, H - 1))
    x2, y2 = int(np.clip(np.ceil(x2), x1 + 1, W)), int(np.clip(np.ceil(y2), y1 + 1, H))
    w, h = x2 - x1, y2 - y1
    crop = cv2.resize(proc[y1:y2, x1:x2], (P, P), interpolation=cv2.INTER_AREA if w * h > P * P else cv2.INTER_LINEAR)
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB)
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    f = []
    # colour histograms
    f += list(_hist(hsv[..., 0], 18, (0, 180))) + list(_hist(hsv[..., 1], 8, (0, 256))) + list(_hist(hsv[..., 2], 8, (0, 256)))
    for k in range(3):
        f += list(_hist(lab[..., k], 8, (0, 256)))
    for img3 in (hsv, lab):
        for k in range(3):
            ch = img3[..., k].astype(np.float32)
            f += [ch.mean() / 255.0, ch.std() / 255.0]
    # colour-band coverage + dominant band blob shape
    bands = [b for b, v in seg[cls]["bands"].items() if v.get("enabled", True)]
    fills = [_frac(masks[cls][b], x1, y1, x2, y2) for b in bands]
    f += fills
    dom = bands[int(np.argmax(fills))] if bands else None
    if dom is not None and max(fills) > 0:
        sub = (masks[cls][dom][y1:y2, x1:x2] > 0).astype(np.uint8)
        n, lab_cc, stats, _ = cv2.connectedComponentsWithStats(sub, connectivity=8)
        i = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        cx, cy, cw, ch_, ca = stats[i]
        comp = (lab_cc[cy:cy + ch_, cx:cx + cw] == i).astype(np.uint8)
        shp = blob_shape(comp)
        hu = cv2.HuMoments(cv2.moments(comp, binaryImage=True)).ravel()
        hu = -np.sign(hu) * np.log10(np.abs(hu) + 1e-30)
        hu = np.clip(hu, -40, 40)
        f += [ca / float(w * h), shp["extent"], shp["solidity"], cw / float(ch_), min(shp["dome"], 5.0)] + list(hu)
    else:
        f += [0.0, 0.0, 0.0, 0.0, 1.0] + [0.0] * 7
    # geometry / relative position
    f += [w / float(h), w / float(W), h / float(H), np.log((w * h) / float(W * H) + 1e-9), (x1 + x2) / (2.0 * W), (y1 + y2) / (2.0 * H)]
    # HOG (gradient / edge descriptor)
    f += list(hog(gray, orientations=9, pixels_per_cell=(16, 16), cells_per_block=(2, 2), block_norm="L2-Hys", feature_vector=True))
    # LBP texture
    lbp = local_binary_pattern(gray, 8, 1, method="uniform")
    f += list(_hist(lbp, 10, (0, 10)))
    # Canny edge density
    f += [float((cv2.Canny(gray, 50, 150) > 0).mean())]
    # context
    f += [
        _frac(masks["vest_union"], x1 - 0.5 * w, y2, x2 + 0.5 * w, y2 + 3.0 * h),
        _frac(masks["skin"], x1, y2, x2, y2 + 1.0 * h),
        _frac(masks["helmet_union"], x1, y1 - 0.6 * h, x2, y1),
        _frac(masks["skin"], x1, y1 - 0.6 * h, x2, y1),
        _frac(masks["special_union"], x1, y1 - 0.6 * h, x2, y1),
    ]
    return np.asarray(f, dtype=np.float32)


def boxes_features(proc, masks, boxes_proc, cls, seg) -> np.ndarray:
    D = len(feature_names(cls, seg))
    if len(boxes_proc) == 0:
        return np.zeros((0, D), np.float32)
    return np.vstack([box_features(proc, masks, b, cls, seg) for b in boxes_proc])
