"""Region-based segmentation (primary) with boundary cues (watershed, dome shape) as refinement.

Pipeline per image:
    preprocess (resize + bilateral/Gaussian blur)
    -> HSV (+ optional Lab) colour thresholding per colour band
    -> morphological opening (remove specks) + closing (fill holes, several kernel sizes)
    -> connected components -> filter by area / aspect / solidity
    -> watershed on distance transform to split merged blobs
    -> shape + position check for low-chroma helmets (white / black)
    -> candidate boxes (in processed-image coordinates)
"""
from __future__ import annotations

import cv2
import numpy as np

from ppe_common import dedupe, iou_matrix  # noqa: F401


def _ellipse(k):
    k = max(1, int(k))
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))


# --------------------------------------------------------------------------- preprocessing
def preprocess(img: np.ndarray, seg: dict):
    h, w = img.shape[:2]
    scale = min(1.0, seg["max_side"] / max(h, w))
    if scale < 1.0:
        img = cv2.resize(img, (int(round(w * scale)), int(round(h * scale))), interpolation=cv2.INTER_AREA)
    if seg["blur"] == "bilateral":
        b = seg["bilateral"]
        img = cv2.bilateralFilter(img, b["d"], b["sigma_color"], b["sigma_space"])
    elif seg["blur"] == "gaussian":
        k = seg["gaussian_kernel"] | 1
        img = cv2.GaussianBlur(img, (k, k), 0)
    return img, scale


# --------------------------------------------------------------------------- colour masks
def _range_mask(img3, ranges):
    ranges = np.asarray(ranges, dtype=np.int32).reshape(-1, 2, 3)
    m = np.zeros(img3.shape[:2], np.uint8)
    for lo, hi in ranges:
        m |= cv2.inRange(img3, lo.astype(np.uint8), hi.astype(np.uint8))
    return m


def color_masks(img: np.ndarray, seg: dict) -> dict:
    """Return {'helmet': {band: mask}, 'vest': {...}, 'skin': mask, 'helmet_union', 'vest_union', 'special_union'}.
    Masks are uint8 {0,255}, after morphological opening."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    ycc = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)
    k_open = _ellipse(seg["open_kernel"])
    mode = seg.get("lab_mode", "none")
    out = {}
    for cls in ("helmet", "vest"):
        out[cls] = {}
        for name, band in seg[cls]["bands"].items():
            if not band.get("enabled", True):
                continue
            m = _range_mask(hsv, band["hsv"])
            if band.get("lab") and mode != "none":
                lm = _range_mask(lab, band["lab"])
                m = (m | lm) if mode == "or" else (m & lm)
            out[cls][name] = cv2.morphologyEx(m, cv2.MORPH_OPEN, k_open)
    skin = _range_mask(ycc, seg["skin_ycrcb"])
    out["skin"] = cv2.morphologyEx(skin, cv2.MORPH_OPEN, k_open)
    zeros = np.zeros(img.shape[:2], np.uint8)
    hb = seg["helmet"]["bands"]
    out["helmet_union"] = _union([m for n, m in out["helmet"].items() if not hb[n].get("special")], zeros)
    out["special_union"] = _union([m for n, m in out["helmet"].items() if hb[n].get("special")], zeros)
    out["vest_union"] = _union(list(out["vest"].values()), zeros)
    return out


def _union(ms, zeros):
    u = zeros.copy()
    for m in ms:
        u |= m
    return u


# --------------------------------------------------------------------------- shape helpers
def blob_shape(comp: np.ndarray):
    """comp: bool/uint8 mask cropped to the blob bbox. Returns dict of shape descriptors."""
    comp = (comp > 0).astype(np.uint8)
    area = float(comp.sum())
    h, w = comp.shape
    if area == 0:
        return dict(area=0.0, solidity=0.0, extent=0.0, dome=1.0)
    cnts, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    hull_area = max(cv2.contourArea(cv2.convexHull(np.vstack(cnts))), 1.0)
    solidity = min(1.0, area / hull_area)
    extent = area / float(h * w)
    rows = comp.sum(axis=1).astype(float)
    q = max(1, h // 4)
    top, bot = rows[:q].mean(), rows[-q:].mean()
    dome = (top + 1e-6) / (bot + 1e-6)
    return dict(area=area, solidity=solidity, extent=extent, dome=dome)


def support_below(box, support_mask):
    """Fraction of support pixels (skin / vest colour) in the region just below a box (top-of-person check)."""
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    H, W = support_mask.shape
    rx1, rx2 = int(max(0, x1 - 0.5 * w)), int(min(W, x2 + 0.5 * w))
    ry1, ry2 = int(min(H, y2)), int(min(H, y2 + 2.0 * h))
    if rx2 <= rx1 or ry2 <= ry1:
        return 0.0
    return float((support_mask[ry1:ry2, rx1:rx2] > 0).mean())


def _watershed_split(img, comp_full_bbox, x, y, fg_ratio):
    """Split a merged blob using watershed on its distance transform. Returns list of (x1,y1,x2,y2, mask)."""
    comp = (comp_full_bbox > 0).astype(np.uint8)
    dist = cv2.distanceTransform(comp, cv2.DIST_L2, 5)
    if dist.max() <= 0:
        return []
    sure_fg = (dist >= fg_ratio * dist.max()).astype(np.uint8)
    n, markers = cv2.connectedComponents(sure_fg)
    if n <= 2:  # background + single marker -> nothing to split
        return []
    markers = markers + 1
    markers[(comp > 0) & (sure_fg == 0)] = 0  # unknown region
    markers[comp == 0] = 1                     # background
    h, w = comp.shape
    patch = np.ascontiguousarray(img[y:y + h, x:x + w])
    markers = cv2.watershed(patch, markers.astype(np.int32))
    parts = []
    for lbl in range(2, n + 1):
        m = (markers == lbl) & (comp > 0)
        if m.sum() == 0:
            continue
        ys, xs = np.where(m)
        parts.append((x + xs.min(), y + ys.min(), x + xs.max() + 1, y + ys.max() + 1, m[ys.min():ys.max() + 1, xs.min():xs.max() + 1]))
    return parts


# --------------------------------------------------------------------------- candidates
def generate_candidates(img: np.ndarray, masks: dict, cls: str, seg: dict, return_info: bool = False):
    """Candidate boxes (x1,y1,x2,y2) in processed-image coords for one class."""
    c = seg[cls]
    H, W = img.shape[:2]
    max_area = c["max_area_frac"] * H * W
    amin, amax = c["aspect_range"]
    ws = c.get("watershed", {})
    sp = c.get("special_shape", {})
    support = cv2.bitwise_or(masks["skin"], masks["vest_union"])
    boxes, info = [], []

    def consider(x1, y1, x2, y2, compmask, band, special, src):
        w, h = x2 - x1, y2 - y1
        if w <= 1 or h <= 1:
            return
        area = float((compmask > 0).sum())
        if area < c["min_area_px"] or area > max_area:
            return
        ar = w / h
        if not (amin <= ar <= amax):
            return
        shp = blob_shape(compmask)
        if shp["solidity"] < c["min_solidity"]:
            return
        if special:  # white / black helmet: needs dome shape + support below (top-of-person)
            if not (sp["aspect_range"][0] <= ar <= sp["aspect_range"][1]):
                return
            if shp["solidity"] < sp["min_solidity"] or shp["dome"] > sp["max_dome_ratio"]:
                return
            if support_below((x1, y1, x2, y2), support) < sp["min_support"]:
                return
        pads = c.get("box_pad", 0.0)
        for pad in (pads if isinstance(pads, (list, tuple)) else [pads]):
            bx = (max(0, x1 - pad * w), max(0, y1 - pad * h), min(W, x2 + pad * w), min(H, y2 + pad * h))
            boxes.append(bx)
            info.append(dict(band=band, src=src, solidity=shp["solidity"], extent=shp["extent"], area=area))

    for band, m0 in masks[cls].items():
        special = bool(c["bands"][band].get("special"))
        for ck in c["close_kernels"]:
            m = cv2.morphologyEx(m0, cv2.MORPH_CLOSE, _ellipse(ck)) if ck > 1 else m0
            n, lab, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
            if n <= 1:
                continue
            areas = stats[1:, cv2.CC_STAT_AREA]
            idx = np.where((areas >= c["min_area_px"]) & (areas <= max(max_area, ws.get("min_area_px", 0)) * 4))[0] + 1
            for i in idx:
                x, y, w, h, a = stats[i]
                comp = lab[y:y + h, x:x + w] == i
                consider(x, y, x + w, y + h, comp, band, special, f"cc{ck}")
                if ws.get("enabled") and a >= ws["min_area_px"]:
                    shp = blob_shape(comp)
                    if shp["solidity"] <= ws["max_solidity"]:
                        for (px1, py1, px2, py2, pm) in _watershed_split(img, comp, x, y, ws["fg_ratio"]):
                            consider(px1, py1, px2, py2, pm, band, special, f"ws{ck}")

    if not boxes:
        out = np.zeros((0, 4), float)
        return (out, []) if return_info else out
    boxes = np.array(boxes, float)
    # rank by blob quality, dedupe near-identical proposals, cap the count
    q = np.array([d["solidity"] * (0.5 + 0.5 * d["extent"]) * np.log1p(d["area"]) for d in info])
    order = np.argsort(-q)
    boxes = boxes[order]
    info = [info[i] for i in order]
    keep = dedupe(boxes, seg.get("dedupe_iou", 0.85))[: c["max_candidates"]]
    boxes = boxes[keep]
    info = [info[i] for i in keep]
    return (boxes, info) if return_info else boxes


def analyze(img_bgr: np.ndarray, seg: dict, classes=("helmet", "vest")):
    """Full segmentation of one original image. Returns proc image, scale, masks, {cls: boxes in ORIGINAL coords}."""
    proc, scale = preprocess(img_bgr, seg)
    masks = color_masks(proc, seg)
    cands = {c: generate_candidates(proc, masks, c, seg) / scale for c in classes}
    return proc, scale, masks, cands


def overlay(proc: np.ndarray, masks: dict, cands_proc: dict, gt_proc: dict | None = None):
    """Visualisation: tinted colour masks + candidate boxes (+ GT)."""
    vis = proc.copy()
    tint = np.zeros_like(vis)
    tint[masks["helmet_union"] > 0] = (0, 200, 255)
    tint[masks["special_union"] > 0] = (200, 200, 200)
    tint[masks["vest_union"] > 0] = (60, 220, 60)
    sel = tint.any(axis=2)
    vis[sel] = (0.55 * vis[sel] + 0.45 * tint[sel]).astype(np.uint8)
    for cls, color in (("vest", (0, 140, 0)), ("helmet", (0, 120, 255))):
        for b in cands_proc.get(cls, []):
            x1, y1, x2, y2 = map(int, b)
            cv2.rectangle(vis, (x1, y1), (x2, y2), color, 1)
    if gt_proc:
        for cls, bxs in gt_proc.items():
            for b in bxs:
                x1, y1, x2, y2 = map(int, b)
                cv2.rectangle(vis, (x1, y1), (x2, y2), (255, 0, 255), 2)
    return vis
