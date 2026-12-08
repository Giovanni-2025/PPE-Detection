"""Video / webcam inference wrapper around 08_infer.PPEDetector.

Usage:
  python 09_infer_video.py --input path/to/video.mp4
  python 09_infer_video.py --input path/to/video.mp4 --stride 5 --show
  python 09_infer_video.py --input 0 --stride 5 --show
"""
import argparse
import importlib
from pathlib import Path

import cv2
import pandas as pd

from ppe_common import COLORS, draw_box, load_config, path, set_seed

PPEDetector = importlib.import_module("08_infer").PPEDetector


def main():
    ap = argparse.ArgumentParser(description="Run classical PPE detector on a video file or webcam.")
    ap.add_argument("--input", required=True, help="Path to video file (e.g. my_video.mp4) or '0' for webcam")
    ap.add_argument("--out", default=None, help="Output annotated .mp4 path (default: outputs/inference/<stem>_pred.mp4)")
    ap.add_argument("--stride", type=int, default=5, help="Run detector every N frames (default: 5)")
    ap.add_argument("--max-frames", type=int, default=0, help="Stop after N frames (0 = full video)")
    ap.add_argument("--model", default=None, choices=[None, "rf", "xgb", "knn", "mlp"], help="Override best model")
    ap.add_argument("--threshold", type=float, default=None, help="Override tuned score threshold")
    ap.add_argument("--show", action="store_true", help="Show live preview window (press 'q' to quit)")
    args = ap.parse_args()

    cfg = load_config()
    set_seed(cfg["seed"])
    det = PPEDetector(cfg, args.model, args.threshold)
    print(f"Loaded models: {det.names}, thresholds: {det.thr}")

    is_cam = args.input.isdigit()
    src = int(args.input) if is_cam else args.input
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video source: {args.input}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if not is_cam else 0

    if args.out:
        out_path = Path(args.out)
    else:
        stem = f"webcam_{args.input}" if is_cam else Path(args.input).stem
        out_path = path(cfg, "outputs", "inference", f"{stem}_pred.mp4")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    if not writer.isOpened():
        cap.release()
        raise RuntimeError(f"Could not open VideoWriter for: {out_path}")

    frame_idx = 0
    last_dets = []
    rows = []
    times = []
    stride = max(1, args.stride)

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if frame_idx % stride == 0:
                last_dets, tm = det(frame)
                times.append(tm["total"])
                for d in last_dets:
                    rows.append(dict(frame=frame_idx, time_s=round(frame_idx / fps, 3), **d))
                n_h = sum(d["cls"] == "helmet" for d in last_dets)
                n_v = sum(d["cls"] == "vest" for d in last_dets)
                progress = f"{frame_idx}/{total_frames}" if total_frames > 0 else str(frame_idx)
                print(f"Frame {progress}: {n_h} helmet, {n_v} vest ({tm['total'] * 1000:.0f} ms)")

            t = max(2, w // 600)
            for d in last_dets:
                draw_box(
                    frame,
                    (d["x1"], d["y1"], d["x2"], d["y2"]),
                    COLORS[d["cls"]],
                    f"{d['cls']} {d['score']:.2f}",
                    t,
                )

            writer.write(frame)
            if args.show:
                cv2.imshow("PPE Detection (press q to quit)", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

            frame_idx += 1
            if args.max_frames > 0 and frame_idx >= args.max_frames:
                break
    finally:
        cap.release()
        writer.release()
        cv2.destroyAllWindows()

    csv_path = out_path.with_name(f"{out_path.stem}_detections.csv")
    pd.DataFrame(rows, columns=["frame", "time_s", "cls", "score", "x1", "y1", "x2", "y2"]).to_csv(csv_path, index=False)
    mean_ms = (sum(times) / len(times) * 1000) if times else 0.0
    print(f"Done: {frame_idx} frames ({len(times)} detected, avg {mean_ms:.0f} ms/frame)")
    print(f"Annotated video -> {out_path}")
    print(f"Detections CSV  -> {csv_path}")


if __name__ == "__main__":
    main()
