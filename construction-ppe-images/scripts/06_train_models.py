"""Phase 4: train one binary classifier per class (helmet-vs-not, vest-vs-not) with four model families:
Random Forest, XGBoost, KNN and ANN (MLPClassifier).

* Train/test split = existing folders (training / testing); the testing split is NOT touched here.
* Hyper-parameters: GridSearchCV with 5-fold GroupKFold (groups = image, so crops of one image never
  leak across folds) on the sampled labelled rows of the training split.
* StandardScaler is part of every pipeline, so it is fit on training folds only (T3.4).
* Detection threshold: the best configuration is refit on the train subset only, then the score threshold
  that maximises detection F1 is picked on the held-out validation subset (full candidate set, NMS, IoU>=0.5).
* Final model = best configuration refit on the whole training split. Saved to models/<cls>_<model>.pkl.
* Best model per class (highest validation detection F1) -> models/best_<cls>.pkl.
"""
import argparse
import json
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from detection_eval import best_threshold, detections_with_flags
from ppe_common import CLASSES, gt_boxes_by_image, load_boxes, load_config, path, set_seed


def model_space(name, seed):
    if name == "rf":
        pipe = Pipeline([("scaler", StandardScaler()), ("clf", RandomForestClassifier(n_estimators=400, max_features="sqrt", class_weight="balanced_subsample", random_state=seed, n_jobs=1))])
        grid = {"clf__max_depth": [None, 20], "clf__min_samples_leaf": [1, 3]}
    elif name == "xgb":
        pipe = Pipeline([("scaler", StandardScaler()), ("clf", XGBClassifier(n_estimators=400, subsample=0.8, colsample_bytree=0.5, tree_method="hist", eval_metric="logloss", random_state=seed, n_jobs=1))])
        grid = {"clf__max_depth": [4, 6], "clf__learning_rate": [0.05, 0.1]}
    elif name == "knn":
        pipe = Pipeline([("scaler", StandardScaler()), ("pca", PCA(n_components=40, random_state=seed)), ("clf", KNeighborsClassifier())])
        grid = {"clf__n_neighbors": [5, 15, 31], "clf__weights": ["uniform", "distance"]}
    elif name == "mlp":
        pipe = Pipeline([("scaler", StandardScaler()), ("clf", MLPClassifier(early_stopping=True, max_iter=400, random_state=seed))])
        grid = {"clf__hidden_layer_sizes": [(128,), (256, 64)], "clf__alpha": [1e-4, 1e-2]}
    else:
        raise ValueError(name)
    return pipe, grid


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", default=None)
    args = ap.parse_args()
    cfg = load_config()
    seed = cfg["seed"]
    set_seed(seed)
    det_cfg = cfg["detection"]
    models = args.models or cfg["training"]["models"]
    boxes = load_boxes(cfg, "training")
    summary = {}
    sp = path(cfg, "models", "model_summary.json")
    if sp.exists():
        summary = json.loads(sp.read_text())

    for ci, c in enumerate(CLASSES):
        d = joblib.load(path(cfg, "features", f"{c}_training.pkl"))
        meta, X = d["meta"], d["X"]
        gt = gt_boxes_by_image(boxes, ci)
        tr = (meta.sampled & meta.label.isin([0, 1])).to_numpy()
        Xtr, ytr, gtr = X[tr], meta.label.to_numpy()[tr], meta.image.to_numpy()[tr]
        sub_tr = tr & (meta.subset == "train").to_numpy()
        val_c = ((meta.subset == "val") & (meta.source == "cand")).to_numpy()
        val_images = sorted(meta.loc[meta.subset == "val", "image"].unique())
        # images of the val subset without any candidate still count for GT
        all_val = pd.read_csv(path(cfg, "labels", "training", "images.csv"))
        val_images = sorted(all_val.loc[all_val.subset == "val", "image"])
        # standalone scaler fit on training rows only (pipelines carry their own copy)
        joblib.dump(StandardScaler().fit(Xtr), path(cfg, "models", f"{c}_scaler.pkl"))
        print(f"\n===== {c}: train rows={len(ytr)} (pos={ytr.sum()}, neg={(ytr == 0).sum()}), features={X.shape[1]}")
        summary.setdefault(c, {})
        for m in models:
            t = time.time()
            pipe, grid = model_space(m, seed)
            gs = GridSearchCV(pipe, grid, cv=GroupKFold(n_splits=cfg["training"]["cv_folds"]), scoring=cfg["training"]["scoring"], n_jobs=-1, refit=True)
            gs.fit(Xtr, ytr, groups=gtr)
            # threshold tuning on the validation subset with a model that never saw it
            est = clone(gs.best_estimator_).fit(X[sub_tr], meta.label.to_numpy()[sub_tr])
            s_val = est.predict_proba(X[val_c])[:, 1]
            det, n_gt = detections_with_flags(meta[val_c], s_val, gt, val_images, det_cfg["nms_iou"], det_cfg["match_iou"])
            bt = best_threshold(det, n_gt)
            joblib.dump(gs.best_estimator_, path(cfg, "models", f"{c}_{m}.pkl"))
            summary[c][m] = dict(best_params={k.replace("clf__", ""): (list(v) if isinstance(v, tuple) else v) for k, v in gs.best_params_.items()},
                                 cv_score=float(gs.best_score_), cv_metric=cfg["training"]["scoring"], threshold=float(bt["threshold"]),
                                 val_detection={k: float(v) for k, v in bt.items()}, train_seconds=round(time.time() - t, 1))
            print(f"{c}/{m}: cv {cfg['training']['scoring']}={gs.best_score_:.3f} params={gs.best_params_} | val det @thr={bt['threshold']}: "
                  f"P={bt['precision']:.3f} R={bt['recall']:.3f} F1={bt['f1']:.3f} AP={bt['AP']:.3f} ({time.time() - t:.0f}s)")
        best = max((k for k in summary[c] if k in ("rf", "xgb", "knn", "mlp")), key=lambda k: summary[c][k]["val_detection"]["f1"])
        summary[c]["best_model"] = best
        joblib.dump(dict(model=joblib.load(path(cfg, "models", f"{c}_{best}.pkl")), name=best, threshold=summary[c][best]["threshold"]),
                    path(cfg, "models", f"best_{c}.pkl"))
        print(f"best {c} model: {best}")
        sp.write_text(json.dumps(summary, indent=2))
    print(f"summary -> {sp}")


if __name__ == "__main__":
    main()
