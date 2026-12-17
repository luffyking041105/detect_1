# Camera motion between frames (drone drifts a bit). LK flow on corners outside
# the detection boxes + RANSAC similarity transform.
import cv2
import numpy as np

IDENTITY = np.array([[1.0, 0.0, 0.0],
                     [0.0, 1.0, 0.0]])


class CameraMotion:
    def __init__(self, scale=0.5, max_corners=1000):
        self.scale = scale
        self.max_corners = max_corners
        self.prev_gray = None
        self.prev_boxes = None

    def _mask(self, shape, boxes):
        mask = np.full(shape, 255, dtype=np.uint8)
        if boxes is not None:
            for x1, y1, x2, y2 in (boxes * self.scale).astype(int):
                # pad a bit, the box is tight and the shadow moves too
                cv2.rectangle(mask, (x1 - 3, y1 - 3), (x2 + 3, y2 + 3), 0, -1)
        return mask

    def estimate(self, frame, boxes):
        # returns 2x3 affine prev frame -> this frame. boxes are used to mask
        # the feature points on the next call
        A = self.measure(frame)
        self.set_boxes(boxes)
        return A

    def set_boxes(self, boxes):
        self.prev_boxes = None if boxes is None else np.asarray(boxes)[:, :4]

    def measure(self, frame):
        # needs only the frame + the *previous* frame's boxes, so track.py runs
        # it on a CPU thread while the GPU detects this frame; call set_boxes()
        # with this frame's boxes afterwards
        small = cv2.resize(frame, None, fx=self.scale, fy=self.scale,
                           interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

        A = IDENTITY.copy()
        if self.prev_gray is not None:
            pts = cv2.goodFeaturesToTrack(self.prev_gray, self.max_corners, 0.01, 8,
                                          mask=self._mask(gray.shape, self.prev_boxes))
            if pts is not None and len(pts) >= 20:
                nxt, st, _ = cv2.calcOpticalFlowPyrLK(self.prev_gray, gray, pts, None,
                                                      winSize=(21, 21), maxLevel=3)
                ok = st.ravel() == 1
                if ok.sum() >= 20:
                    est, inl = cv2.estimateAffinePartial2D(pts[ok], nxt[ok],
                                                           method=cv2.RANSAC,
                                                           ransacReprojThreshold=1.0)
                    if est is not None and inl.sum() >= 15:
                        A = est
                        A[:, 2] /= self.scale  # back to full-res pixels

        self.prev_gray = gray
        return A
