"""Shared utilities: config loading, paths, seeding, box geometry, NMS, I/O."""
from __future__ import annotations

import copy
import os
import random
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent  # construction-ppe-images/
os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / ".mplcache"))
CONFIG_PATH = PROJECT_ROOT / "config.yaml"
TUNED_PATH = PROJECT_ROOT / "tuned.yaml"
CLASSES = ("helmet", "vest")
SPLITS = ("training", "testing")


# --------------------------------------------------------------------------- config
def _deep_update(base: dict, upd: dict) -> dict:
    for k, v in upd.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            _deep_update(base[k], v)
        else:
            base[k] = v
    return base


def load_config(use_tuned: bool = True) -> dict:
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if use_tuned and TUNED_PATH.exists():
        with open(TUNED_PATH, "r", encoding="utf-8") as f:
            tuned = yaml.safe_load(f) or {}
        _deep_update(cfg, tuned)
    return cfg


def path(cfg: dict, key: str, *parts) -> Path:
    p = cfg["paths"][key]
    if isinstance(p, dict):
        p = p[parts[0]]
        parts = parts[1:]
    p = (PROJECT_ROOT / p).resolve()
    return p.joinpath(*parts) if parts else p


def ensure_dirs(cfg: dict) -> None:
    for key in ("labels", "crops", "features", "models", "outputs"):
        path(cfg, key).mkdir(parents=True, exist_ok=True)
    for s in SPLITS:
        path(cfg, "labels", s).mkdir(parents=True, exist_ok=True)
    for c in CLASSES:
        for kind in ("pos", "neg"):
            path(cfg, "crops", f"{c}_{kind}").mkdir(parents=True, exist_ok=True)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def copy_cfg(cfg):
    return copy.deepcopy(cfg)


def md_table(df: pd.DataFrame) -> str:
    """Minimal markdown table writer (no tabulate dependency)."""
    def fmt(v):
        if isinstance(v, float):
            return "" if np.isnan(v) else f"{v:.3f}"
        return str(v)
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(fmt(r[c]) for c in cols) + " |")
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- data
def load_images_table(cfg: dict, split: str) -> pd.DataFrame:
    df = pd.read_csv(path(cfg, "labels", split, "images.csv"))
    lim = cfg["data"].get("limit_images")
    if lim:
        df = df.sort_values("image").head(int(lim))
    return df.reset_index(drop=True)


def load_boxes(cfg: dict, split: str) -> pd.DataFrame:
    return pd.read_csv(path(cfg, "labels", split, "boxes.csv"))


def gt_boxes_by_image(boxes: pd.DataFrame, cls_id: int) -> dict:
    sub = boxes[boxes["class"] == cls_id]
    return {img: g[["x1", "y1", "x2", "y2"]].to_numpy(float) for img, g in sub.groupby("image")}


def imread(p) -> np.ndarray:
    img = cv2.imread(str(p), cv2.IMREAD_COLOR)
    if img is None:  # handles non-ascii paths
        data = np.fromfile(str(p), dtype=np.uint8)
        img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(p)
    return img


# --------------------------------------------------------------------------- geometry
def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU between boxes a (N,4) and b (M,4) in x1,y1,x2,y2."""
    a = np.asarray(a, float).reshape(-1, 4)
    b = np.asarray(b, float).reshape(-1, 4)
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    ab = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / np.maximum(aa[:, None] + ab[None, :] - inter, 1e-9)


def nms(boxes: np.ndarray, scores: np.ndarray, iou_thr: float) -> np.ndarray:
    """Greedy non-maximum suppression. Returns kept indices (sorted by score)."""
    boxes = np.asarray(boxes, float).reshape(-1, 4)
    if len(boxes) == 0:
        return np.zeros(0, int)
    order = np.argsort(-scores)
    keep = []
    while len(order):
        i = order[0]
        keep.append(i)
        if len(order) == 1:
            break
        ious = iou_matrix(boxes[i:i + 1], boxes[order[1:]])[0]
        order = order[1:][ious <= iou_thr]
    return np.array(keep, int)


def dedupe(boxes: np.ndarray, iou_thr: float) -> np.ndarray:
    """Remove near-duplicate boxes (no scores; keeps first occurrence)."""
    if len(boxes) == 0:
        return np.zeros(0, int)
    return np.sort(nms(boxes, -np.arange(len(boxes), dtype=float), iou_thr))


def pad_box(box, pad, W, H):
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    return (max(0, x1 - pad * w), max(0, y1 - pad * h), min(W, x2 + pad * w), min(H, y2 + pad * h))


def match_detections(pred: np.ndarray, scores: np.ndarray, gt: np.ndarray, iou_thr: float):
    """Greedy score-ordered matching. Returns (is_tp per pred [in input order], matched gt mask)."""
    pred = np.asarray(pred, float).reshape(-1, 4)
    gt = np.asarray(gt, float).reshape(-1, 4)
    tp = np.zeros(len(pred), bool)
    used = np.zeros(len(gt), bool)
    if len(pred) == 0 or len(gt) == 0:
        return tp, used
    ious = iou_matrix(pred, gt)
    for i in np.argsort(-scores):
        cand = np.where(~used & (ious[i] >= iou_thr))[0]
        if len(cand):
            j = cand[np.argmax(ious[i, cand])]
            used[j] = True
            tp[i] = True
    return tp, used


def average_precision(scores: np.ndarray, tp: np.ndarray, n_gt: int):
    """VOC-style all-point interpolated AP. Returns (ap, precision curve, recall curve)."""
    if n_gt == 0:
        return float("nan"), np.array([]), np.array([])
    if len(scores) == 0:
        return 0.0, np.array([]), np.array([])
    order = np.argsort(-scores)
    tp = tp[order].astype(float)
    ctp = np.cumsum(tp)
    cfp = np.cumsum(1 - tp)
    rec = ctp / n_gt
    prec = ctp / np.maximum(ctp + cfp, 1e-9)
    mrec = np.concatenate([[0], rec, [1]])
    mpre = np.concatenate([[0], prec, [0]])
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    ap = float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))
    return ap, prec, rec


# --------------------------------------------------------------------------- drawing
COLORS = {"helmet": (0, 200, 255), "vest": (60, 220, 60), "gt": (255, 80, 80), "fp": (0, 0, 255), "fn": (255, 0, 255)}


def draw_box(img, box, color, label=None, thick=2):
    x1, y1, x2, y2 = [int(round(v)) for v in box]
    cv2.rectangle(img, (x1, y1), (x2, y2), color, thick)
    if label:
        fs = max(0.4, img.shape[1] / 2500)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, fs, 1)
        cv2.rectangle(img, (x1, max(0, y1 - th - 4)), (x1 + tw + 2, y1), color, -1)
        cv2.putText(img, label, (x1 + 1, y1 - 3), cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 0, 0), 1, cv2.LINE_AA)
    return img


def montage(images, ncols=8, cell=96, labels=None):
    n = len(images)
    nrows = max(1, int(np.ceil(n / ncols)))
    canvas = np.full((nrows * cell, ncols * cell, 3), 255, np.uint8)
    for k, im in enumerate(images):
        r, c = divmod(k, ncols)
        h, w = im.shape[:2]
        s = cell / max(h, w)
        im2 = cv2.resize(im, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)
        y0 = r * cell + (cell - im2.shape[0]) // 2
        x0 = c * cell + (cell - im2.shape[1]) // 2
        canvas[y0:y0 + im2.shape[0], x0:x0 + im2.shape[1]] = im2
        if labels:
            cv2.putText(canvas, str(labels[k]), (c * cell + 2, r * cell + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 0, 255), 1)
    return canvas


def fit_for_display(img, max_side=1280):
    h, w = img.shape[:2]
    s = min(1.0, max_side / max(h, w))
    return cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA) if s < 1 else img
