# YOLO wrapper. Default weights: YOLO11m fine-tuned on VisDrone.
import numpy as np
import torch
from ultralytics import YOLO

# VisDrone class ids
VISDRONE_BICYCLE = 2
VISDRONE_MOTOR = 9
TWO_WHEELER_CLASSES = [VISDRONE_BICYCLE, VISDRONE_MOTOR]


class Detector:
    def __init__(self, weights, imgsz=1920, conf=0.10, iou=0.5, device=None, fp16=True):
        self.model = YOLO(weights)
        self.imgsz = imgsz
        self.conf = conf
        self.iou = iou
        self.device = device if device is not None else (0 if torch.cuda.is_available() else "cpu")
        # fp16 only makes sense on GPU
        self.quantize = 16 if (fp16 and self.device != "cpu") else 32

    def __call__(self, frame):
        """Returns (N, 6) array: x1, y1, x2, y2, score, cls."""
        r = self.model.predict(frame, imgsz=self.imgsz, conf=self.conf, iou=self.iou,
                               classes=TWO_WHEELER_CLASSES,
                               # bicycle vs motor is often ambiguous at 15 px, and the
                               # model sometimes fires both on one object -> class-agnostic NMS
                               agnostic_nms=True,
                               device=self.device, quantize=self.quantize, verbose=False)[0]
        b = r.boxes
        if len(b) == 0:
            return np.zeros((0, 6), dtype=np.float32)
        return np.concatenate([b.xyxy.cpu().numpy(),
                               b.conf.cpu().numpy()[:, None],
                               b.cls.cpu().numpy()[:, None]], axis=1).astype(np.float32)
