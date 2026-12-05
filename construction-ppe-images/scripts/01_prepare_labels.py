"""Phase 0/1: create folders, parse construction-ppe.ndjson, export helmet/vest box CSVs and a label summary.

Outputs
  labels/<split>/boxes.csv    image,class,class_name,orig_class,x_center,y_center,width,height,x1,y1,x2,y2,img_w,img_h
  labels/<split>/persons.csv  person boxes (used only to sample hard negatives)
  labels/<split>/images.csv   image,img_w,img_h,subset   (subset = train|val for the training split, test otherwise)
  outputs/label_summary.csv / .md / label_summary.png
"""
import json
import sys

from ppe_common import SPLITS, ensure_dirs, load_config, md_table, path, set_seed
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def main():
    cfg = load_config()
    set_seed(cfg["seed"])
    ensure_dirs(cfg)
    keep = {int(k): int(v) for k, v in cfg["data"]["keep_classes"].items()}
    names = {int(k): v for k, v in cfg["data"]["class_names"].items()}
    split_map = cfg["data"]["split_map"]

    rows, persons, images = [], [], []
    missing = 0
    with open(path(cfg, "ndjson"), "r", encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            if rec.get("type") != "image":
                continue
            split = split_map.get(rec["split"])
            if split is None:
                continue
            fname, W, H = rec["file"], int(rec["width"]), int(rec["height"])
            if not path(cfg, "images", split, fname).exists():
                missing += 1
                continue
            images.append(dict(split=split, image=fname, img_w=W, img_h=H))
            for b in rec.get("annotations", {}).get("boxes", []):
                cid, xc, yc, bw, bh = int(b[0]), *map(float, b[1:5])
                px = dict(split=split, image=fname, x_center=xc, y_center=yc, width=bw, height=bh,
                          x1=(xc - bw / 2) * W, y1=(yc - bh / 2) * H, x2=(xc + bw / 2) * W, y2=(yc + bh / 2) * H,
                          img_w=W, img_h=H)
                if cid in keep:
                    rows.append(dict(px, **{"class": keep[cid], "class_name": names[keep[cid]], "orig_class": cid}))
                elif cid == 5:
                    persons.append(px)
    if missing:
        print(f"WARNING: {missing} images listed in ndjson were not found on disk", file=sys.stderr)

    boxes = pd.DataFrame(rows)
    pers = pd.DataFrame(persons)
    imgs = pd.DataFrame(images)
    rng = np.random.default_rng(cfg["seed"])
    imgs["subset"] = "test"
    tr = imgs.index[imgs.split == "training"].to_numpy().copy()
    rng.shuffle(tr)
    n_val = int(round(len(tr) * cfg["data"]["val_fraction"]))
    imgs.loc[tr, "subset"] = "train"
    imgs.loc[tr[:n_val], "subset"] = "val"

    cols = ["image", "class", "class_name", "orig_class", "x_center", "y_center", "width", "height",
            "x1", "y1", "x2", "y2", "img_w", "img_h"]
    for s in SPLITS:
        boxes[boxes.split == s][cols].to_csv(path(cfg, "labels", s, "boxes.csv"), index=False)
        pers[pers.split == s].drop(columns="split").to_csv(path(cfg, "labels", s, "persons.csv"), index=False)
        imgs[imgs.split == s][["image", "img_w", "img_h", "subset"]].to_csv(path(cfg, "labels", s, "images.csv"), index=False)

    # ---------------------------------------------------------------- T1.2 summary
    boxes = boxes.merge(imgs[["image", "subset"]], on="image")
    boxes["w_px"] = boxes.x2 - boxes.x1
    boxes["h_px"] = boxes.y2 - boxes.y1
    boxes["aspect"] = boxes.w_px / boxes.h_px
    boxes["sqrt_area_px"] = np.sqrt(boxes.w_px * boxes.h_px)
    summ = []
    for (s, c), g in boxes.groupby(["split", "class_name"]):
        summ.append(dict(split=s, cls=c, boxes=len(g), images_with_class=g.image.nunique(),
                         images_in_split=int((imgs.split == s).sum()),
                         boxes_per_image=len(g) / max(1, (imgs.split == s).sum()),
                         sqrt_area_px_median=g.sqrt_area_px.median(), sqrt_area_px_p10=g.sqrt_area_px.quantile(0.1),
                         sqrt_area_px_p90=g.sqrt_area_px.quantile(0.9), rel_width_median=g.width.median(),
                         aspect_median=g.aspect.median(), aspect_p10=g.aspect.quantile(0.1), aspect_p90=g.aspect.quantile(0.9),
                         tiny_lt16px=int((g.sqrt_area_px < 16).sum()), small_16_32px=int(((g.sqrt_area_px >= 16) & (g.sqrt_area_px < 32)).sum()),
                         medium_32_96px=int(((g.sqrt_area_px >= 32) & (g.sqrt_area_px < 96)).sum()), large_ge96px=int((g.sqrt_area_px >= 96).sum())))
    summ = pd.DataFrame(summ)
    out = path(cfg, "outputs")
    summ.to_csv(out / "label_summary.csv", index=False)
    with open(out / "label_summary.md", "w", encoding="utf-8") as f:
        f.write("# Label summary (helmet + vest)\n\n")
        f.write(f"Images: training={int((imgs.split=='training').sum())} "
                f"(train subset={int((imgs.subset=='train').sum())}, val subset={int((imgs.subset=='val').sum())}), "
                f"testing={int((imgs.split=='testing').sum())}\n\n")
        f.write(md_table(summ.round(3)))
        f.write("\n")

    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    for c, g in boxes.groupby("class_name"):
        ax[0].hist(np.log10(g.sqrt_area_px), bins=40, alpha=0.6, label=c)
        ax[1].hist(np.clip(g.aspect, 0, 4), bins=40, alpha=0.6, label=c)
        ax[2].scatter(g.x_center, g.y_center, s=2, alpha=0.3, label=c)
    ax[0].set_xlabel("log10 sqrt(box area) [px]"); ax[0].set_title("Box size")
    ax[1].set_xlabel("aspect w/h"); ax[1].set_title("Aspect ratio")
    ax[2].invert_yaxis(); ax[2].set_title("Box centres (normalised)")
    for a in ax:
        a.legend()
    fig.tight_layout()
    fig.savefig(out / "label_summary.png", dpi=110)
    print(summ[["split", "cls", "boxes", "images_with_class", "sqrt_area_px_median", "aspect_median"]].to_string(index=False))
    print(f"subsets: {imgs.subset.value_counts().to_dict()}")


if __name__ == "__main__":
    main()
