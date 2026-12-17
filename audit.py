# Filmstrips of random tracks to check ID switches by eye.
# usage: python audit.py --n 30 --seed 0
import argparse
import os

import cv2
import numpy as np

from evaluate import load_cache, run
from tracker import TrackerConfig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", default="data/saigon_10fps.mp4")
    ap.add_argument("--cache", default="outputs/dets.npz")
    ap.add_argument("--out", default="outputs/audit")
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--min-life", type=int, default=20, help="frames")
    ap.add_argument("--per-sheet", type=int, default=10)
    args = ap.parse_args()

    per_frame, warps, W, H = load_cache(args.cache)
    log, moving, _ = run(per_frame, warps, W, H, TrackerConfig())
    cands = sorted(t for t, a in log.items() if moving.get(t) and len(a) >= args.min_life)
    rng = np.random.default_rng(args.seed)
    pick = sorted(rng.choice(cands, size=min(args.n, len(cands)), replace=False))
    print(f"{len(cands)} candidate tracks, sampled {len(pick)}")

    cap = cv2.VideoCapture(args.video)
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)

    os.makedirs(args.out, exist_ok=True)
    R, Z = 32, 3  # crop half-size, zoom
    rows = []
    for tid in pick:
        a = log[tid]
        row = []
        for k in np.linspace(0, len(a) - 1, 8).astype(int):
            f, cx, cy, w, h = a[k]
            img = frames[int(f)]
            pad = cv2.copyMakeBorder(img, R, R, R, R, cv2.BORDER_CONSTANT)
            x, y = int(round(cx)) + R, int(round(cy)) + R
            crop = pad[y - R:y + R, x - R:x + R].copy()
            crop = cv2.resize(crop, None, fx=Z, fy=Z, interpolation=cv2.INTER_NEAREST)
            c = R * Z
            cv2.rectangle(crop, (int(c - w / 2 * Z) - 2, int(c - h / 2 * Z) - 2),
                          (int(c + w / 2 * Z) + 2, int(c + h / 2 * Z) + 2), (0, 0, 255), 1)
            cv2.putText(crop, f"f{int(f)}", (3, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
            row.append(crop)
        strip = np.hstack(row)
        label = np.zeros((strip.shape[0], 70, 3), np.uint8)
        cv2.putText(label, f"#{tid}", (4, strip.shape[0] // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (255, 255, 255), 1)
        rows.append(np.hstack([label, strip]))

    for s in range(0, len(rows), args.per_sheet):
        path = os.path.join(args.out, f"sheet_{s // args.per_sheet:02d}.jpg")
        cv2.imwrite(path, np.vstack(rows[s:s + args.per_sheet]))
        print("wrote", path)


if __name__ == "__main__":
    main()
