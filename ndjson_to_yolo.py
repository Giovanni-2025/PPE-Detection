"""Convert an Ultralytics NDJSON dataset export into a standard YOLO folder.

Usage:  python ndjson_to_yolo.py construction-ppe.ndjson [output_dir]
Needs:  pip install requests pyyaml tqdm
Note:   image URLs in the file are signed and EXPIRE (this file: ~12 Dec 2026),
        so run the download soon.
"""
import json, sys
from pathlib import Path
import requests, yaml
from tqdm import tqdm

src = Path(sys.argv[1])
out = Path(sys.argv[2] if len(sys.argv) > 2 else "construction-ppe")

rows = [json.loads(l) for l in src.open(encoding="utf-8") if l.strip()]
meta, images = rows[0], [r for r in rows[1:] if r.get("type") == "image"]
names = {int(k): v for k, v in meta["class_names"].items()}

for split in ("train", "val", "test"):
    (out / "images" / split).mkdir(parents=True, exist_ok=True)
    (out / "labels" / split).mkdir(parents=True, exist_ok=True)

failed = []
for r in tqdm(images):
    split = r.get("split", "train")
    name = r["file"]
    img_path = out / "images" / split / name
    if not img_path.exists():
        try:
            resp = requests.get(r["url"], timeout=60)
            resp.raise_for_status()
            img_path.write_bytes(resp.content)
        except Exception as e:
            failed.append((name, str(e)))
            continue
    lines = []
    for b in r["annotations"].get("boxes", []):
        cls, x, y, w, h = b
        lines.append(f"{int(cls)} {x:.6f} {y:.6f} {w:.6f} {h:.6f}")
    (out / "labels" / split / (Path(name).stem + ".txt")).write_text("\n".join(lines))

yaml.safe_dump(
    {"path": str(out.resolve()), "train": "images/train", "val": "images/val", "names": names},
    (out / "data.yaml").open("w"), sort_keys=False)

print(f"Done. {len(images)-len(failed)} images ok, {len(failed)} failed.")
for n, e in failed[:10]:
    print("FAILED", n, e)
print("Train with: yolo train data=%s/data.yaml model=yolov8n.pt epochs=100 imgsz=640" % out)
