# Detect + track moving two-wheelers in a 10 FPS 720p video.
# usage: python track.py --video data/saigon_10fps.mp4 --out outputs
# writes tracked.mp4, tracks.txt (MOT format), dets.npz, timing.json
import argparse
import colorsys
import json
import os
import queue
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import cv2
import imageio_ffmpeg
import numpy as np
import torch

from detector import Detector
from tracker import CameraMotion, Tracker, TrackerConfig
from tracker.appearance import colour_features


def id_color(i):
    # golden-ratio hue spacing so neighbouring IDs get different colours
    h = (i * 0.618033988749895) % 1.0
    r, g, b = colorsys.hsv_to_rgb(h, 0.85, 1.0)
    return int(b * 255), int(g * 255), int(r * 255)


def draw(frame, tracker, show_static):
    vis = frame.copy()
    if show_static:
        for t in tracker.static_tracks():
            x1, y1, x2, y2 = t.box().astype(int)
            cv2.rectangle(vis, (x1, y1), (x2, y2), (140, 140, 140), 1)

    for t in tracker.visible_tracks():
        col = id_color(t.display_id)
        x1, y1, x2, y2 = t.box().astype(int)
        pts = np.array(list(t.history)[-10:], dtype=np.int32)
        if len(pts) > 1:
            cv2.polylines(vis, [pts], False, col, 1, cv2.LINE_AA)
        cv2.rectangle(vis, (x1 - 1, y1 - 1), (x2 + 1, y2 + 1), col, 1)
        cv2.putText(vis, str(t.display_id), (x1, y1 - 3), cv2.FONT_HERSHEY_SIMPLEX,
                    0.38, col, 1, cv2.LINE_AA)

    n = len(tracker.visible_tracks())
    hud = f"frame {tracker.frame_idx:4d} | moving two-wheelers in view: {n:3d}"
    cv2.rectangle(vis, (0, 0), (360, 24), (0, 0, 0), -1)
    cv2.putText(vis, hud, (8, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return vis


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", default="data/saigon_10fps.mp4")
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--weights", default="weights/visdrone_yolo11m.pt")
    ap.add_argument("--imgsz", type=int, default=1920)
    ap.add_argument("--conf", type=float, default=0.10, help="detector threshold (= tracker low_thr)")
    ap.add_argument("--device", default=None, help="0 for first GPU, 'cpu' for CPU")
    ap.add_argument("--fp32", action="store_true", help="disable FP16 inference")
    ap.add_argument("--no-cmc", action="store_true", help="disable camera motion compensation")
    ap.add_argument("--show-static", action="store_true", help="draw stationary tracks in grey")
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--no-video", action="store_true", help="skip writing the annotated video")
    ap.add_argument("--sequential", action="store_true",
                    help="no overlap: decode, detect and CMC one after another (old timing)")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise SystemExit(f"could not open {args.video}")
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    src_fps = cap.get(cv2.CAP_PROP_FPS)
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"{args.video}: {W}x{H} @ {src_fps:.1f} FPS, {n_frames} frames")
    if abs(src_fps - 10) > 0.5:
        print("WARNING: expected 10 FPS input, run prepare_clip.py first")

    device = args.device
    if device is not None and device.isdigit():
        device = int(device)
    det = Detector(args.weights, imgsz=args.imgsz, conf=args.conf, device=device, fp16=not args.fp32)
    cmc = CameraMotion()
    cfg = TrackerConfig(low_thr=args.conf)
    tracker = Tracker(cfg, img_size=(W, H))

    writer = None
    if not args.no_video:
        writer = imageio_ffmpeg.write_frames(os.path.join(args.out, "tracked.mp4"), (W, H),
                                             fps=10, codec="libx264", quality=7,
                                             macro_block_size=1, ffmpeg_log_level="error")
        writer.send(None)

    # warm-up so CUDA init / cudnn autotune doesn't land in the timings
    ok, first = cap.read()
    if not ok:
        raise SystemExit("empty video")
    for _ in range(3):
        det(first)
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    # Efficiency: a 3-stage pipeline, connected by small queues
    #   reader thread : decode frame t+2
    #   detect thread : GPU detects frame t+1, CMC for t+1 runs alongside it
    #                   on a CPU thread (OpenCV releases the GIL)
    #   main thread   : colour + tracker + drawing/encoding for frame t
    # CMC only needs the previous frame's boxes and the tracker still sees the
    # frames strictly in order, so the output is identical to --sequential.
    limit = args.max_frames or None

    def detect_and_cmc(frame):
        if args.no_cmc:
            dets = det(frame)
            sync()
            return dets, None
        if args.sequential:
            dets = det(frame)
            sync()
            A = cmc.measure(frame)
        else:
            fut = pool.submit(cmc.measure, frame)
            dets = det(frame)
            sync()
            A = fut.result()
        cmc.set_boxes(dets[:, :4])
        return dets, A

    def read_frames():
        n = 0
        while limit is None or n < limit:
            ok, f = cap.read()
            if not ok:
                return
            n += 1
            yield f

    def threaded(gen, maxsize=4):
        # run a generator on its own thread, hand its items over through a queue
        q = queue.Queue(maxsize=maxsize)
        err = []

        def work():
            try:
                for item in gen:
                    q.put(item)
            except BaseException as e:  # re-raised on the main thread
                err.append(e)
            finally:
                q.put(None)
        threading.Thread(target=work, daemon=True).start()
        while (item := q.get()) is not None:
            yield item
        if err:
            raise err[0]

    det_ms = []

    def detected(frames):
        for f in frames:
            a = time.perf_counter()
            dets, A = detect_and_cmc(f)
            det_ms.append(time.perf_counter() - a)
            yield f, dets, A

    pool = ThreadPoolExecutor(max_workers=1)
    if args.sequential:
        stream = detected(read_frames())
    else:
        stream = threaded(detected(threaded(read_frames(), maxsize=8)), maxsize=2)

    times = {"colour": [], "track": [], "draw_encode": []}
    all_dets, all_warps, mot_rows = [], [], []
    t_start = time.perf_counter()
    i = 0
    for frame, dets, A in stream:
        t2 = time.perf_counter()
        dets = np.hstack([dets, colour_features(frame, dets[:, :4])])
        t3 = time.perf_counter()
        tracker.step(dets, A)
        t4 = time.perf_counter()

        for t in tracker.visible_tracks():
            x1, y1, x2, y2 = t.box()
            mot_rows.append(f"{i + 1},{t.display_id},{x1:.1f},{y1:.1f},{x2 - x1:.1f},{y2 - y1:.1f},"
                            f"{t.score:.3f},-1,-1,-1")
        all_dets.append(dets)
        all_warps.append(np.eye(2, 3) if A is None else A)

        if writer is not None:
            vis = draw(frame, tracker, args.show_static)
            writer.send(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB))
        t5 = time.perf_counter()

        for k, dt in zip(times, (t3 - t2, t4 - t3, t5 - t4)):
            times[k].append(dt)
        i += 1
        if i % 50 == 0:
            print(f"  frame {i}/{n_frames}  dets={len(dets):3d}  "
                  f"moving tracks={len(tracker.visible_tracks()):3d}  "
                  f"{1000 * np.mean(det_ms[-50:]):.0f} ms/frame detect+cmc")

    wall = time.perf_counter() - t_start
    pool.shutdown()
    cap.release()
    if writer is not None:
        writer.close()

    with open(os.path.join(args.out, "tracks.txt"), "w") as f:
        f.write("\n".join(mot_rows) + "\n")
    # flat array, first column = frame index (0-based)
    flat = np.concatenate([np.hstack([np.full((len(d), 1), k), d]) for k, d in enumerate(all_dets)])
    np.savez_compressed(os.path.join(args.out, "dets.npz"), dets=flat,
                        warps=np.array(all_warps), size=np.array([W, H]))

    ms = {"detect+cmc": 1000 * float(np.mean(det_ms)),
          **{k: 1000 * float(np.mean(v)) for k, v in times.items()}}
    summary = {
        "frames": i,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() and device != "cpu" else "cpu",
        "weights": args.weights, "imgsz": args.imgsz, "fp16": not args.fp32,
        "pipelined": not args.sequential,
        "ms_per_frame (stage time; stages overlap when pipelined)": ms,
        "end_to_end_fps (decode -> detect -> track -> draw -> encode, wall clock)": i / wall,
        "moving_track_ids": tracker._next_display_id - 1,
    }
    with open(os.path.join(args.out, "timing.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
