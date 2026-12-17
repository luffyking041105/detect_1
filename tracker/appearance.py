# Colour descriptor for tiny boxes: mean L, a, b + std of L.
import cv2
import numpy as np

N_FEAT = 4


def colour_features(frame_bgr, boxes):
    H, W = frame_bgr.shape[:2]
    out = np.zeros((len(boxes), N_FEAT), dtype=np.float32)
    for i, (x1, y1, x2, y2) in enumerate(np.asarray(boxes)[:, :4]):
        x1, y1 = max(int(round(x1)), 0), max(int(round(y1)), 0)
        x2, y2 = min(int(round(x2)), W), min(int(round(y2)), H)
        if x2 - x1 < 2 or y2 - y1 < 2:
            continue
        lab = cv2.cvtColor(frame_bgr[y1:y2, x1:x2], cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float32)
        out[i, :3] = lab.mean(0)
        out[i, 3] = lab[:, 0].std()
    return out
