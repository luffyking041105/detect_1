# Throughput of detect + colour + cmc + track for a few detector settings.
# usage: python benchmark.py   (or --device cpu --frames 30)
import argparse
import json
import platform
import time

import cv2
import numpy as np
import torch

from detector import Detector
from tracker import CameraMotion, Tracker, TrackerConfig
from tracker.appearance import colour_features

CONFIGS = [
    ("weights/visdrone_yolo11m.pt", 1920),   # default
    ("weights/visdrone_yolo11s.pt", 1920),
    ("weights/visdrone_yolo11m.pt", 1280),
    ("weights/visdrone_yolo11s.pt", 1280),
]


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def bench(frames, weights, imgsz, device):
    det = Detector(weights, imgsz=imgsz, device=device)
    for f in frames[:5]:
        det(f)
    cmc, trk = CameraMotion(), Tracker(TrackerConfig(), img_size=frames[0].shape[1::-1])
    t = {"detect": [], "colour": [], "cmc": [], "track": []}
    n_det = []
    for f in frames:
        sync(); a = time.perf_counter()
        d = det(f); sync(); b = time.perf_counter()
        d = np.hstack([d, colour_features(f, d[:, :4])]); c = time.perf_counter()
        A = cmc.estimate(f, d[:, :4]); e = time.perf_counter()
        trk.step(d, A); g = time.perf_counter()
        for k, v in zip(t, (b - a, c - b, e - c, g - e)):
            t[k].append(v * 1000)
        n_det.append(len(d))
    ms = {k: round(float(np.mean(v)), 1) for k, v in t.items()}
    total = sum(ms.values())
    return {"model": weights.split("/")[-1].replace(".pt", ""), "imgsz": imgsz, **ms,
            "total ms": round(total, 1), "FPS": round(1000 / total, 1),
            "dets/frame": round(float(np.mean(n_det)), 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", default="data/saigon_10fps.mp4")
    ap.add_argument("--frames", type=int, default=200)
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", default="outputs/benchmark.json")
    args = ap.parse_args()

    device = args.device
    if device is None:
        device = 0 if torch.cuda.is_available() else "cpu"
    elif device.isdigit():
        device = int(device)

    cap = cv2.VideoCapture(args.video)
    frames = []
    while len(frames) < args.frames:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)

    hw = {"cpu": platform.processor(),
          "gpu": torch.cuda.get_device_name(0) if device != "cpu" else None,
          "torch": torch.__version__, "frames": len(frames)}
    print(hw)
    rows = []
    for w, sz in CONFIGS:
        r = bench(frames, w, sz, device)
        rows.append(r)
        print(r, flush=True)

    cols = list(rows[0].keys())
    print("\n| " + " | ".join(cols) + " |")
    print("|---" * len(cols) + "|")
    for r in rows:
        print("| " + " | ".join(str(r[c]) for c in cols) + " |")
    with open(args.out, "w") as f:
        json.dump({"hardware": hw, "results": rows}, f, indent=2)


if __name__ == "__main__":
    main()
