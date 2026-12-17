# Two-wheeler detections per frame for different detector settings.
# usage: python compare_detectors.py
import cv2
import numpy as np
import torch
from torchvision.ops import nms
from ultralytics import YOLO

COCO_TWO_WHEEL = [1, 3]       # bicycle, motorcycle
VD_TWO_WHEEL = [2, 9]         # bicycle, motor


def predict(model, img, imgsz, classes):
    r = model.predict(img, imgsz=imgsz, conf=0.10, classes=classes, agnostic_nms=True, verbose=False)[0]
    return r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()


def predict_tiled(model, img, classes):
    # 2x2 overlapping tiles of 720x400, each upscaled to 1280 by the model
    H, W = img.shape[:2]
    tw, th = 720, 400
    B, S = [], []
    for x0 in (0, W - tw):
        for y0 in (0, H - th):
            b, s = predict(model, img[y0:y0 + th, x0:x0 + tw], 1280, classes)
            B.append(b + [x0, y0, x0, y0])
            S.append(s)
    B, S = np.concatenate(B), np.concatenate(S)
    keep = nms(torch.from_numpy(B).float(), torch.from_numpy(S).float(), 0.5).numpy()
    return B[keep], S[keep]


def main():
    cap = cv2.VideoCapture("data/saigon_10fps.mp4")
    frames = []
    for i in range(600):
        ok, f = cap.read()
        if not ok:
            break
        if i % 30 == 0:
            frames.append(f)

    coco = YOLO("yolo11s.pt")  # COCO weights, included in the repo (ultralytics re-downloads if missing)
    vd_s = YOLO("weights/visdrone_yolo11s.pt")
    vd_m = YOLO("weights/visdrone_yolo11m.pt")
    setups = [
        ("COCO yolo11s @1280", lambda f: predict(coco, f, 1280, COCO_TWO_WHEEL)),
        ("COCO yolo11s @1920", lambda f: predict(coco, f, 1920, COCO_TWO_WHEEL)),
        ("VisDrone yolo11s @1280", lambda f: predict(vd_s, f, 1280, VD_TWO_WHEEL)),
        ("VisDrone yolo11m @1280", lambda f: predict(vd_m, f, 1280, VD_TWO_WHEEL)),
        ("VisDrone yolo11s @1920", lambda f: predict(vd_s, f, 1920, VD_TWO_WHEEL)),
        ("VisDrone yolo11m @1920", lambda f: predict(vd_m, f, 1920, VD_TWO_WHEEL)),
        ("VisDrone yolo11m 2x2 tiles", lambda f: predict_tiled(vd_m, f, VD_TWO_WHEEL)),
    ]
    print("| setup | dets/frame (conf>=0.10) | dets/frame (conf>=0.35) | median box side (px) |")
    print("|---|---|---|---|")
    for name, fn in setups:
        n_all, n_hi, sides = [], [], []
        for f in frames:
            b, s = fn(f)
            n_all.append(len(b))
            n_hi.append(int((s >= 0.35).sum()))
            sides += list(np.maximum(b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]))
        med = f"{np.median(sides):.1f}" if sides else "-"
        print(f"| {name} | {np.mean(n_all):.1f} | {np.mean(n_hi):.1f} | {med} |", flush=True)


if __name__ == "__main__":
    main()
