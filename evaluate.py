# No ground truth for this clip, so this reruns the tracker on the cached
# detections and computes proxy metrics + ablations + a frame rate test.
# usage: python evaluate.py
import argparse
import json
from dataclasses import replace

import numpy as np

from tracker import Tracker, TrackerConfig
from tracker.tracker import CONFIRMED

FPS = 10


def load_cache(path):
    z = np.load(path)
    flat, warps, (W, H) = z["dets"], z["warps"], z["size"]
    n = len(warps)
    per_frame = [flat[flat[:, 0] == k, 1:] for k in range(n)]
    return per_frame, warps, int(W), int(H)


def run(per_frame, warps, W, H, cfg, use_cmc=True, step=1):
    # step > 1 = only every step-th frame (warps of skipped frames are combined),
    # frame numbers in the log stay in 10 FPS indexing
    trk = Tracker(cfg, img_size=(W, H))
    log = {}  # tid -> list of (frame, cx, cy, w, h)
    moving = {}
    moving_since = {}
    acc = np.eye(3)
    for k, (d, A) in enumerate(zip(per_frame, warps)):
        acc = np.vstack([A, [0, 0, 1]]) @ acc
        if k % step:
            continue
        trk.step(d, acc[:2] if use_cmc else None)
        acc = np.eye(3)
        for t in trk.tracks:
            if t.state == CONFIRMED and t.misses == 0:
                cx, cy = t.center
                log.setdefault(t.tid, []).append((k, cx, cy, t.w, t.h))
                moving[t.tid] = t.moving
                if t.moving:
                    moving_since.setdefault(t.tid, k)
    log = {tid: np.array(v) for tid, v in log.items()}
    # how long each track was confirmed-but-stationary before it got its ID
    held_back = {tid: (f - log[tid][0, 0]) / FPS for tid, f in moving_since.items()}
    return log, moving, held_back


def scaled_config(cfg, step):
    """Same physical model at a lower frame rate (all KF quantities are per frame)."""
    return replace(cfg,
                   init_vel_std=cfg.init_vel_std * step,
                   accel_std=cfg.accel_std * step ** 2,
                   max_age=max(cfg.max_age // step, 2),
                   move_window=max(cfg.move_window // step, 4),
                   move_thr=cfg.move_thr)


def ref_transforms(warps):
    # inverse of (frame 0 -> frame k) for every k, to put points in frame-0 coords
    G = np.eye(3)
    inv = []
    for A in warps:
        G = np.vstack([A, [0, 0, 1]]) @ G
        inv.append(np.linalg.inv(G))
    return np.array(inv)


def to_ref(Ginv, frames, pts):
    M = Ginv[frames.astype(int)]
    return np.einsum('nij,nj->ni', M[:, :2, :2], pts) + M[:, :2, 2]


def proxy_metrics(log, moving, held_back, Ginv, W, H, n_frames):
    mv = {tid: a for tid, a in log.items() if moving.get(tid)}
    static = [tid for tid in log if not moving.get(tid)]
    lives = np.array([(a[-1, 0] - a[0, 0] + 1) / FPS for a in mv.values()]) if mv else np.zeros(1)
    ref = {tid: to_ref(Ginv, a[:, 0], a[:, 1:3]) for tid, a in mv.items()}

    # re-births: a track dies inside the image and a new one appears within 1 s
    # close to where the dead one should have got to
    starts = [(tid, int(a[0, 0]), ref[tid][0]) for tid, a in mv.items()]
    rebirths = 0
    for tid, a in mv.items():
        f1 = int(a[-1, 0])
        x, y = a[-1, 1:3]
        if f1 >= n_frames - 2 or x < 20 or y < 20 or x > W - 20 or y > H - 20:
            continue
        r = ref[tid]
        vel = (r[-1] - r[-3]) / max(a[-1, 0] - a[-3, 0], 1) if len(a) >= 3 else np.zeros(2)
        size = np.median(np.maximum(a[:, 3], a[:, 4]))
        for tid2, f0, q in starts:
            gap = f0 - f1
            if tid2 != tid and 0 < gap <= FPS and \
                    np.linalg.norm(q - (r[-1] + vel * gap)) < max(2.5 * size, 25):
                rebirths += 1
                break

    # swaps: physically implausible velocity change over 3+3 observed frames
    events, steps = 0, 0
    for tid, a in mv.items():
        f, r = a[:, 0], ref[tid]
        flagged_prev = False
        for i in range(3, len(a) - 3):
            if f[i + 3] - f[i - 3] != 6:   # need 6 consecutive observed frames
                flagged_prev = False
                continue
            v0 = (r[i] - r[i - 3]) / 3
            v1 = (r[i + 3] - r[i]) / 3
            steps += 1
            flag = np.linalg.norm(v1 - v0) > 2.5
            if flag and not flagged_prev:
                events += 1          # count a burst of flagged frames once
            flagged_prev = flag

    return {
        "moving IDs": len(mv),
        "static suppressed": len(static),
        "median life (s)": round(float(np.median(lives)), 1),
        "tracks >= 3 s (%)": round(100 * float(np.mean(lives >= 3)), 1),
        "re-births": rebirths,
        "swaps / 1k steps": round(1000 * events / max(steps, 1), 2),
        # stationary for >= 3 s before getting a public ID (bikes waiting at the light)
        "held >= 3 s": int(sum(v >= 3 for v in held_back.values())),
    }


def data_stats(per_frame, log, moving, Ginv, high_thr):
    allb = np.concatenate([d for d in per_frame if len(d)])
    hi = allb[allb[:, 4] >= high_thr]
    side = np.maximum(hi[:, 2] - hi[:, 0], hi[:, 3] - hi[:, 1])

    disp, rel, no_overlap, n = [], [], 0, 0
    for tid, a in log.items():
        if not moving.get(tid):
            continue
        r = to_ref(Ginv, a[:, 0], a[:, 1:3])
        for i in range(1, len(a)):
            if a[i, 0] - a[i - 1, 0] != 1:
                continue
            dx, dy = np.abs(r[i] - r[i - 1])
            w, h = a[i, 3], a[i, 4]
            d = np.hypot(dx, dy)
            disp.append(d)
            rel.append(d / max(w, h))
            # two equal-size boxes have zero IoU once the centre moved by the
            # full width (or height)
            no_overlap += (dx >= w) or (dy >= h)
            n += 1
    disp, rel = np.array(disp), np.array(rel)
    return {
        "detections/frame (all, conf>=0.10)": round(len(allb) / len(per_frame), 1),
        "detections/frame (conf>=%.2f)" % high_thr: round(len(hi) / len(per_frame), 1),
        "box max-side median (px)": round(float(np.median(side)), 1),
        "box max-side p90 (px)": round(float(np.percentile(side, 90)), 1),
        "boxes under 40 px (%)": round(100 * float(np.mean(side < 40)), 1),
        "boxes under 20 px (%)": round(100 * float(np.mean(side < 20)), 1),
        "moving: displacement/frame median (px)": round(float(np.median(disp)), 1),
        "moving: displacement/frame p90 (px)": round(float(np.percentile(disp, 90)), 1),
        "moving: displacement / own size, median": round(float(np.median(rel)), 2),
        "moving: consecutive boxes with zero overlap (%)": round(100 * no_overlap / max(n, 1), 1),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="outputs/dets.npz")
    ap.add_argument("--out", default="outputs/eval.json")
    args = ap.parse_args()

    per_frame, warps, W, H = load_cache(args.cache)
    Ginv = ref_transforms(warps)
    base = TrackerConfig()

    variants = [
        ("full (default)",            base, True),
        ("no camera-motion comp.",    base, False),
        ("Mahalanobis, no log|S|",    replace(base, cost_type="mahal"), True),
        ("no low-conf pass",          replace(base, use_low_pass=False), True),
        ("no colour term",            replace(base, use_appearance=False), True),
        ("hard colour gate (6 sigma)", replace(base, app_gate=6.0, app_cap=1e9), True),
        ("IoU cost (SORT-style)",     replace(base, cost_type="iou", use_appearance=False), True),
        ("no sustained-motion check", replace(base, sustained_motion=False), True),
    ]

    results = {}
    full_log = None
    for name, cfg, cmc in variants:
        log, moving, held = run(per_frame, warps, W, H, cfg, cmc)
        results[name] = proxy_metrics(log, moving, held, Ginv, W, H, len(per_frame))
        if full_log is None:
            full_log, full_moving = log, moving
        print(f"{name:28s} {results[name]}", flush=True)

    stats = data_stats(per_frame, full_log, full_moving, Ginv, base.high_thr)
    print("\ndata:")
    for k, v in stats.items():
        print(f"  {k:52s} {v}")

    # markdown table for the README
    cols = list(next(iter(results.values())).keys())
    print("\n| variant | " + " | ".join(cols) + " |")
    print("|---" * (len(cols) + 1) + "|")
    for name, r in results.items():
        print(f"| {name} | " + " | ".join(str(r[c]) for c in cols) + " |")

    # drop frames (5 and 3.3 FPS) so bikes move further between frames
    stress = {}
    keys = ["moving IDs", "median life (s)", "tracks >= 3 s (%)", "re-births"]
    print("\nframe-rate stress test (swap metric needs 10 FPS, so it's left out):")
    for step in (1, 2, 3):
        for name, cfg in (("NLL (ours)", base), ("IoU", replace(base, cost_type="iou", use_appearance=False))):
            log, moving, held = run(per_frame, warps, W, H, scaled_config(cfg, step), True, step)
            m = proxy_metrics(log, moving, held, Ginv, W, H, len(per_frame))
            stress[f"{10 / step:.1f} FPS, {name}"] = {k: m[k] for k in keys}
            print(f"  {10 / step:4.1f} FPS  {name:11s} {stress[f'{10 / step:.1f} FPS, {name}']}", flush=True)

    with open(args.out, "w") as f:
        json.dump({"data": stats, "variants": results, "stress": stress}, f, indent=2)


if __name__ == "__main__":
    main()
