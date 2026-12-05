"""Phase 5 + T7.2/T7.3: evaluation on the TESTING split.

* Crop-level classification metrics (sampled labelled rows: GT positives + candidate positives + hard negatives):
  precision / recall / F1 / ROC-AUC / AP at p>=0.5, confusion matrices.
* Detection-level metrics on full images: candidates -> classifier score -> NMS -> IoU>=0.5 matching with
  GT. Precision / recall / F1 at the threshold tuned on the validation subset, and AP (area under the PR curve).
* Candidate-recall upper bound of the segmentation stage, recall per box-size bucket.
* Model comparison table, PR curves, confusion matrices, failure-case and good/bad galleries -> outputs/.
"""
import json

import cv2
import joblib
import numpy as np
import pandas as pd

from ppe_common import CLASSES, COLORS, draw_box, fit_for_display, gt_boxes_by_image, imread, iou_matrix, load_boxes, load_config, load_images_table, md_table, path, set_seed, average_precision
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import average_precision_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score

from detection_eval import detections_with_flags, metrics_at

MODEL_NAMES = {"rf": "Random Forest", "xgb": "XGBoost", "knn": "KNN", "mlp": "ANN (MLP)"}


def draw_eval(img, gt, det_img, thr, cls):
    vis = img.copy()
    t = max(2, img.shape[1] // 600)
    d = det_img[det_img.score >= thr]
    matched = np.zeros(len(gt), bool)
    if len(d) and len(gt):
        ious = iou_matrix(d[d.tp][["x1", "y1", "x2", "y2"]].to_numpy(), gt)
        if ious.size:
            matched = ious.max(axis=0) >= 0.5
    for b, m in zip(gt, matched):
        if not m:
            draw_box(vis, b, COLORS["fn"], "FN", t)
    for r in d.itertuples():
        draw_box(vis, (r.x1, r.y1, r.x2, r.y2), COLORS[cls] if r.tp else COLORS["fp"], f"{cls} {r.score:.2f}" + ("" if r.tp else " FP"), t)
    return vis


def main():
    cfg = load_config()
    set_seed(cfg["seed"])
    det_cfg = cfg["detection"]
    out = path(cfg, "outputs")
    summary = json.loads(path(cfg, "models", "model_summary.json").read_text())
    imgs = load_images_table(cfg, "testing")
    test_images = sorted(imgs.image)
    boxes = load_boxes(cfg, "testing")
    boxes = boxes[boxes.image.isin(test_images)]
    cls_rows, det_rows, size_rows = [], [], []
    pr_curves = {}
    cms = {}
    det_store = {}

    for ci, c in enumerate(CLASSES):
        d = joblib.load(path(cfg, "features", f"{c}_testing.pkl"))
        meta, X = d["meta"], d["X"]
        gt = gt_boxes_by_image(boxes, ci)
        n_gt_total = int(sum(len(v) for v in gt.values()))
        crop = (meta.sampled & meta.label.isin([0, 1])).to_numpy()
        cand = (meta.source == "cand").to_numpy()
        # segmentation upper bound
        covered = 0
        cm_meta = meta[cand]
        for im, g in gt.items():
            cb = cm_meta.loc[cm_meta.image == im, ["x1", "y1", "x2", "y2"]].to_numpy()
            if len(cb):
                covered += int((iou_matrix(g, cb).max(axis=1) >= det_cfg["match_iou"]).sum())
        cand_recall = covered / max(1, n_gt_total)
        for m in [k for k in ("rf", "xgb", "knn", "mlp") if k in summary.get(c, {})]:
            model = joblib.load(path(cfg, "models", f"{c}_{m}.pkl"))
            thr = summary[c][m]["threshold"]
            # ---- crop-level classification
            y = meta.label.to_numpy()[crop]
            p = model.predict_proba(X[crop])[:, 1]
            yhat = (p >= 0.5).astype(int)
            cms[(c, m)] = confusion_matrix(y, yhat, labels=[0, 1])
            cls_rows.append(dict(cls=c, model=MODEL_NAMES[m], n=len(y), pos=int(y.sum()), neg=int((y == 0).sum()),
                                 precision=precision_score(y, yhat, zero_division=0), recall=recall_score(y, yhat), f1=f1_score(y, yhat),
                                 roc_auc=roc_auc_score(y, p), AP=average_precision_score(y, p)))
            # ---- detection-level
            s = model.predict_proba(X[cand])[:, 1]
            det, n_gt = detections_with_flags(meta[cand], s, gt, test_images, det_cfg["nms_iou"], det_cfg["match_iou"])
            mt = metrics_at(det, n_gt, thr)
            det_rows.append(dict(cls=c, model=MODEL_NAMES[m], threshold=thr, gt=n_gt, TP=mt["TP"], FP=mt["FP"], FN=mt["FN"],
                                 precision=mt["precision"], recall=mt["recall"], f1=mt["f1"], AP50=mt["AP"], candidate_recall=cand_recall))
            _, prec, rec = average_precision(det.score.to_numpy(), det.tp.to_numpy(), n_gt)
            pr_curves[(c, m)] = (rec, prec, mt["AP"])
            det_store[(c, m)] = (det, thr)
            # recall per GT size bucket (original pixels, sqrt(area))
            dd = det[det.score >= thr]
            for lo, hi, name in ((0, 32, "small <32px"), (32, 96, "medium 32-96px"), (96, 1e9, "large >=96px")):
                n_b, hit_b = 0, 0
                for im, g in gt.items():
                    sz = np.sqrt((g[:, 2] - g[:, 0]) * (g[:, 3] - g[:, 1]))
                    sel = (sz >= lo) & (sz < hi)
                    n_b += int(sel.sum())
                    pb = dd[(dd.image == im) & dd.tp][["x1", "y1", "x2", "y2"]].to_numpy()
                    if sel.any() and len(pb):
                        hit_b += int((iou_matrix(g[sel], pb).max(axis=1) >= det_cfg["match_iou"]).sum())
                size_rows.append(dict(cls=c, model=MODEL_NAMES[m], size=name, gt=n_b, recall=hit_b / max(1, n_b)))
            print(f"{c}/{m}: crop F1={cls_rows[-1]['f1']:.3f} AUC={cls_rows[-1]['roc_auc']:.3f} | det P={mt['precision']:.3f} R={mt['recall']:.3f} F1={mt['f1']:.3f} AP50={mt['AP']:.3f}")

    cls_df, det_df, size_df = pd.DataFrame(cls_rows), pd.DataFrame(det_rows), pd.DataFrame(size_rows)
    cls_df.to_csv(out / "classification_metrics.csv", index=False)
    det_df.to_csv(out / "detection_metrics.csv", index=False)
    size_df.to_csv(out / "detection_recall_by_size.csv", index=False)

    # ---- comparison table (T5.3 / T7.2)
    comp = det_df[["cls", "model", "precision", "recall", "f1", "AP50"]].merge(
        cls_df[["cls", "model", "f1", "roc_auc"]].rename(columns={"f1": "crop_f1", "roc_auc": "crop_auc"}), on=["cls", "model"])
    with open(out / "results_table.md", "w", encoding="utf-8") as f:
        f.write("# Results on the testing split (202 images)\n\n")
        f.write("## Model comparison (detection @ IoU>=0.5 + crop classification)\n\n")
        f.write(md_table(comp.rename(columns={"precision": "det_P", "recall": "det_R", "f1": "det_F1"})))
        f.write("\n## Detection-level metrics (threshold tuned on validation subset)\n\n" + md_table(det_df))
        f.write("\n## Crop-level classification metrics (p >= 0.5)\n\n" + md_table(cls_df))
        f.write("\n## Detection recall by GT box size\n\n" + md_table(size_df.pivot_table(index=["cls", "model"], columns="size", values="recall").reset_index()))
        f.write("\n## Best hyper-parameters (5-fold GroupKFold CV on training split)\n\n")
        hp = [dict(cls=c, model=MODEL_NAMES[m], params=json.dumps(summary[c][m]["best_params"]), cv_AP=summary[c][m]["cv_score"],
                   val_F1=summary[c][m]["val_detection"]["f1"], threshold=summary[c][m]["threshold"])
              for c in CLASSES for m in ("rf", "xgb", "knn", "mlp") if m in summary.get(c, {})]
        f.write(md_table(pd.DataFrame(hp)))

    # ---- plots (T5.5)
    fig, axs = plt.subplots(1, 2, figsize=(12, 5))
    for ax, c in zip(axs, CLASSES):
        for (cc, m), (rec, prec, apv) in pr_curves.items():
            if cc == c and len(rec):
                ax.plot(rec, prec, label=f"{MODEL_NAMES[m]} (AP50={apv:.3f})")
        ax.set_title(f"{c}: detection PR curve (test)"); ax.set_xlabel("recall"); ax.set_ylabel("precision")
        ax.set_xlim(0, 1); ax.set_ylim(0, 1.02); ax.grid(alpha=0.3); ax.legend()
    fig.tight_layout(); fig.savefig(out / "pr_curves.png", dpi=110); plt.close(fig)

    fig, axs = plt.subplots(2, 4, figsize=(16, 8))
    for i, c in enumerate(CLASSES):
        for j, m in enumerate(("rf", "xgb", "knn", "mlp")):
            ax = axs[i, j]
            if (c, m) not in cms:
                ax.axis("off"); continue
            cm = cms[(c, m)]
            ax.imshow(cm, cmap="Blues")
            for (a, b), v in np.ndenumerate(cm):
                ax.text(b, a, str(v), ha="center", va="center", color="black", fontsize=12)
            ax.set_xticks([0, 1], [f"not {c}", c]); ax.set_yticks([0, 1], [f"not {c}", c])
            ax.set_xlabel("predicted"); ax.set_ylabel("true"); ax.set_title(f"{c} - {MODEL_NAMES[m]}")
    fig.tight_layout(); fig.savefig(out / "confusion_matrices.png", dpi=100); plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 4))
    piv = det_df.pivot(index="model", columns="cls", values="f1")
    piv.plot.bar(ax=ax); ax.set_ylabel("detection F1 (test)"); ax.set_ylim(0, 1); ax.grid(axis="y", alpha=0.3)
    fig.tight_layout(); fig.savefig(out / "model_comparison_f1.png", dpi=110); plt.close(fig)

    # ---- failure analysis + gallery with the best model per class (T5.4 / T7.3)
    fail_dir = out / "failures"; gal_dir = out / "gallery"
    fail_dir.mkdir(exist_ok=True); gal_dir.mkdir(exist_ok=True)
    fail_rows = []
    for ci, c in enumerate(CLASSES):
        best = summary[c]["best_model"]
        det, thr = det_store[(c, best)]
        gt = gt_boxes_by_image(boxes, ci)
        dd = det[det.score >= thr]
        per = []
        for im in test_images:
            g = gt.get(im, np.zeros((0, 4)))
            di = dd[dd.image == im]
            tp = int(di.tp.sum()); fp = len(di) - tp; fn = len(g) - tp
            per.append(dict(cls=c, model=best, image=im, gt=len(g), TP=tp, FP=fp, FN=fn))
        per = pd.DataFrame(per)
        fail_rows.append(per)
        worst_fp = per.sort_values(["FP", "FN"], ascending=False).head(4)
        worst_fn = per[per["gt"] > 0].sort_values(["FN", "FP"], ascending=False).head(4)
        good = per[per["gt"] >= 1].assign(err=lambda x: x["FP"] + x["FN"]).sort_values(["err", "TP"], ascending=[True, False]).head(6)
        for tag, sel in (("fp", worst_fp), ("fn", worst_fn), ("good", good)):
            tiles = []
            for r in sel.itertuples():
                img = imread(path(cfg, "images", "testing", r.image))
                vis = draw_eval(img, gt.get(r.image, np.zeros((0, 4))), det[det.image == r.image], thr, c)
                vis = fit_for_display(vis, 1024)
                name = f"{c}_{tag}_{r.image.rsplit('.', 1)[0]}.jpg"
                cv2.imwrite(str((gal_dir if tag == "good" else fail_dir) / name), vis, [cv2.IMWRITE_JPEG_QUALITY, 85])
                tiles.append(vis)
            if tiles:
                from ppe_common import montage
                cv2.imwrite(str(gal_dir / f"{c}_{'good' if tag == 'good' else 'bad_' + tag}_montage.jpg"), montage(tiles, ncols=3 if len(tiles) > 4 else 2, cell=480))
    pd.concat(fail_rows).to_csv(out / "per_image_errors.csv", index=False)
    print(f"results -> {out / 'results_table.md'}")


if __name__ == "__main__":
    main()
