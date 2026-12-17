# Tracker: Kalman predict -> 3-pass Hungarian matching -> track lifecycle.
# A track only gets a public ID once it is confirmed and has actually moved.
from collections import deque
from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment

from .kalman import KalmanCV

TENTATIVE, CONFIRMED, DELETED = 0, 1, 2

# chi-square 99% quantile with 2 dof
CHI2_99_2DOF = 9.21
BIG = 1e6


@dataclass
class TrackerConfig:
    high_thr: float = 0.35        # detections above this can start / keep tracks
    low_thr: float = 0.10         # between low and high: only used to keep tracks alive
    n_init: int = 3               # hits needed to confirm (0.3 s at 10 FPS)
    max_age: int = 10             # frames a confirmed track may coast (1 s)
    tentative_max_miss: int = 1   # tentative tracks die on the first miss
    accel_std: float = 1.5        # px/frame^2, KF process noise
    init_vel_std: float = 6.0     # px/frame, velocity uncertainty at birth
    gate: float = CHI2_99_2DOF    # Mahalanobis^2 gate
    size_weight: float = 2.0      # weight of |log(area ratio)| in the cost
    max_area_ratio: float = 4.0   # hard gate on size change
    move_window: int = 10         # frames (1 s) used for the "is it moving" test
    move_thr: float = 12.0        # px net displacement inside move_window (~1.3 m/s here)
    sustained_motion: bool = True # False -> naive "net displacement > thr" (ablation)
    border: int = 4               # px; a coasting track whose centre leaves the image is dropped
    # 'nll' (default) | 'mahal' (no log|S| term) | 'iou' (1 - IoU, the usual
    # SORT-style cost; only kept as a baseline for the ablation)
    cost_type: str = "nll"
    iou_min: float = 0.1          # gate for cost_type='iou'
    use_low_pass: bool = True     # False -> skip pass (b) (for the ablation)
    # colour term. sigma = spread of the same bike's descriptor between
    # consecutive frames (measured, rounded up), in Lab units: L, a, b, std(L)
    use_appearance: bool = True
    app_sigma: tuple = (4.0, 1.0, 1.0, 3.0)
    app_gate: float = 0.0         # hard gate on normalised distance, 0 = off (see README)
    app_cap: float = 9.0          # colour cost is capped (3 sigma^2) so it only breaks ties
    app_alpha: float = 0.2        # EMA rate of the track's colour model


class Track:
    def __init__(self, tid, det, cfg):
        x1, y1, x2, y2, score = det[:5]
        w, h = x2 - x1, y2 - y1
        self.tid = tid
        self.display_id = None
        self.kf = KalmanCV((x1 + x2) / 2, (y1 + y2) / 2, max(w, h),
                           accel_std=cfg.accel_std, init_vel_std=cfg.init_vel_std)
        self.w, self.h = w, h
        self.score = score
        self.app_alpha = cfg.app_alpha
        self.app = np.array(det[6:], dtype=np.float64) if len(det) > 6 else None
        self.state = TENTATIVE
        self.hits = 1
        self.misses = 0
        self.age = 1
        # recent centres, kept in current-frame coordinates (warped every frame)
        self.history = deque([self.center.copy()], maxlen=60)
        self.moving = False

    @property
    def center(self):
        return self.kf.x[:2]

    @property
    def size(self):
        return max(self.w, self.h)

    def box(self):
        cx, cy = self.center
        return np.array([cx - self.w / 2, cy - self.h / 2, cx + self.w / 2, cy + self.h / 2])

    def warp(self, A):
        self.kf.warp(A)
        if self.history:
            H = np.array(self.history)
            H = H @ A[:, :2].T + A[:, 2]
            self.history = deque(list(H), maxlen=self.history.maxlen)

    def predict(self):
        self.kf.predict()
        self.age += 1

    def update(self, det):
        x1, y1, x2, y2, score = det[:5]
        w, h = x2 - x1, y2 - y1
        self.kf.update(((x1 + x2) / 2, (y1 + y2) / 2), max(w, h))
        # size is noisy for tiny boxes -> exponential smoothing
        self.w = 0.7 * self.w + 0.3 * w
        self.h = 0.7 * self.h + 0.3 * h
        self.score = 0.7 * self.score + 0.3 * score
        if self.app is not None and len(det) > 6:
            # slow update on purpose: one wrong match shouldn't rewrite who we are
            self.app = (1 - self.app_alpha) * self.app + self.app_alpha * np.asarray(det[6:])
        self.hits += 1
        self.misses = 0
        self.history.append(self.center.copy())

    def mark_missed(self):
        self.misses += 1
        # still record where we think it is, so displacement checks stay sane
        self.history.append(self.center.copy())


class Tracker:
    def __init__(self, cfg=None, img_size=(1280, 720)):
        self.cfg = cfg or TrackerConfig()
        self.W, self.H = img_size
        self.tracks = []
        self._next_tid = 1
        self._next_display_id = 1
        self.frame_idx = 0

    # ------------------------------------------------------------------ cost
    def _cost_matrix(self, tracks, dets, gate):
        if len(tracks) == 0 or len(dets) == 0:
            return np.full((len(tracks), len(dets)), BIG)
        if self.cfg.cost_type == "iou":
            return self._iou_cost(tracks, dets)
        cxy = np.stack([(dets[:, 0] + dets[:, 2]) / 2, (dets[:, 1] + dets[:, 3]) / 2], 1)
        dw = dets[:, 2] - dets[:, 0]
        dh = dets[:, 3] - dets[:, 1]
        d_area = np.maximum(dw * dh, 1.0)

        # batch over tracks: z (T,2), S (T,2,2)
        inn = [t.kf.innovation(t.size) for t in tracks]
        z = np.stack([a for a, _ in inn])
        S = np.stack([b for _, b in inn])
        Sinv = np.linalg.inv(S)
        diff = cxy[None, :, :] - z[:, None, :]                       # (T,N,2)
        m2 = np.einsum('tni,tij,tnj->tn', diff, Sinv, diff)          # squared Mahalanobis

        t_area = np.array([max(t.w * t.h, 1.0) for t in tracks])
        area_ratio = d_area[None, :] / t_area[:, None]

        cost = m2.copy()
        if self.cfg.cost_type == "nll":
            # NLL: log|S| stops a coasting track (big covariance) from stealing
            # a detection from a well-localised neighbour
            cost += np.log(np.linalg.det(S))[:, None]
        cost += self.cfg.size_weight * np.abs(np.log(area_ratio))

        bad = (m2 > gate) | (area_ratio > self.cfg.max_area_ratio) | \
              (area_ratio < 1.0 / self.cfg.max_area_ratio)

        if self.cfg.use_appearance and dets.shape[1] > 6 and tracks[0].app is not None:
            sig = np.asarray(self.cfg.app_sigma)
            t_app = np.stack([t.app for t in tracks])
            a2 = (((t_app[:, None, :] - dets[None, :, 6:]) / sig) ** 2).sum(-1)
            # treated like another independent Gaussian term of the likelihood
            cost += np.minimum(a2, self.cfg.app_cap)
            if self.cfg.app_gate > 0:
                bad |= a2 > self.cfg.app_gate ** 2

        cost[bad] = BIG
        return cost

    def _iou_cost(self, tracks, dets):
        tb = np.stack([t.box() for t in tracks])
        ix1 = np.maximum(tb[:, None, 0], dets[None, :, 0])
        iy1 = np.maximum(tb[:, None, 1], dets[None, :, 1])
        ix2 = np.minimum(tb[:, None, 2], dets[None, :, 2])
        iy2 = np.minimum(tb[:, None, 3], dets[None, :, 3])
        inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
        a_t = (tb[:, 2] - tb[:, 0]) * (tb[:, 3] - tb[:, 1])
        a_d = (dets[:, 2] - dets[:, 0]) * (dets[:, 3] - dets[:, 1])
        iou = inter / (a_t[:, None] + a_d[None, :] - inter + 1e-9)
        cost = 1.0 - iou
        cost[iou < self.cfg.iou_min] = BIG
        return cost

    def _match(self, tracks, dets, gate):
        """Hungarian assignment. Returns (matches, unmatched_track_idx, unmatched_det_idx)."""
        if len(tracks) == 0 or len(dets) == 0:
            return [], list(range(len(tracks))), list(range(len(dets)))
        cost = self._cost_matrix(tracks, dets, gate)
        r, c = linear_sum_assignment(cost)
        matches = [(i, j) for i, j in zip(r, c) if cost[i, j] < BIG]
        mt = {i for i, _ in matches}
        md = {j for _, j in matches}
        return (matches,
                [i for i in range(len(tracks)) if i not in mt],
                [j for j in range(len(dets)) if j not in md])

    # ------------------------------------------------------------------ step
    def step(self, dets, warp=None):
        """dets: (N,5+) array [x1,y1,x2,y2,score,...]; warp: 2x3 affine prev->current."""
        cfg = self.cfg
        self.frame_idx += 1
        dets = np.asarray(dets, dtype=np.float64)
        if dets.size == 0:
            dets = np.zeros((0, 6))

        for t in self.tracks:
            if warp is not None:
                t.warp(warp)
            t.predict()

        high = dets[dets[:, 4] >= cfg.high_thr]
        low = dets[(dets[:, 4] >= cfg.low_thr) & (dets[:, 4] < cfg.high_thr)]

        confirmed = [t for t in self.tracks if t.state == CONFIRMED]
        tentative = [t for t in self.tracks if t.state == TENTATIVE]

        # (a) confirmed vs high
        m_a, um_conf, um_high = self._match(confirmed, high, cfg.gate)
        for i, j in m_a:
            confirmed[i].update(high[j])

        # (b) leftover confirmed vs low-conf boxes (bikes under trees / wires)
        rest_conf = [confirmed[i] for i in um_conf]
        if cfg.use_low_pass and len(low):
            m_b, um_b, _ = self._match(rest_conf, low, cfg.gate)
            for i, j in m_b:
                rest_conf[i].update(low[j])
            still_unmatched = [rest_conf[i] for i in um_b]
        else:
            still_unmatched = rest_conf

        # (c) tentative vs leftover high
        high_left = high[um_high] if len(um_high) else high[:0]
        m_c, um_tent, um_high2 = self._match(tentative, high_left, cfg.gate)
        for i, j in m_c:
            t = tentative[i]
            t.update(high_left[j])
            if t.hits >= cfg.n_init:
                t.state = CONFIRMED

        # misses / deletion
        for t in still_unmatched:
            t.mark_missed()
            cx, cy = t.center
            outside = (cx < -cfg.border or cy < -cfg.border or
                       cx > self.W + cfg.border or cy > self.H + cfg.border)
            if t.misses > cfg.max_age or outside:
                t.state = DELETED
        for i in um_tent:
            t = tentative[i]
            t.mark_missed()
            if t.misses >= cfg.tentative_max_miss:
                t.state = DELETED

        # births
        for j in um_high2:
            self.tracks.append(Track(self._next_tid, high_left[j], cfg))
            self._next_tid += 1

        self.tracks = [t for t in self.tracks if t.state != DELETED]

        # moving test, in stabilised coordinates thanks to the warp
        for t in self.tracks:
            # only on frames where the track was actually observed, so every
            # ID we hand out shows up in the output at least once
            if t.state == CONFIRMED and not t.moving and t.misses == 0 and self._is_moving(t):
                t.moving = True
                t.display_id = self._next_display_id
                self._next_display_id += 1

        return self.tracks

    def _is_moving(self, t):
        # net displacement over move_window >= move_thr, and both halves must move
        # >= move_thr/3 in roughly the same direction (so one jump/jitter doesn't count)
        cfg = self.cfg
        n = cfg.move_window
        if len(t.history) < n + 1:
            return False
        h = list(t.history)
        p0, pm, p1 = h[-n - 1], h[-n // 2 - 1], h[-1]
        d1, d2 = pm - p0, p1 - pm
        if np.linalg.norm(p1 - p0) < cfg.move_thr:
            return False
        if not cfg.sustained_motion:
            return True
        n1, n2 = np.linalg.norm(d1), np.linalg.norm(d2)
        if n1 < cfg.move_thr / 3 or n2 < cfg.move_thr / 3:
            return False
        return float(d1 @ d2) / (n1 * n2) > 0.5   # cos(angle) > 0.5

    def visible_tracks(self):
        """Tracks to draw / write out: confirmed, moving and observed this frame."""
        return [t for t in self.tracks
                if t.state == CONFIRMED and t.moving and t.misses == 0]

    def static_tracks(self):
        return [t for t in self.tracks
                if t.state == CONFIRMED and not t.moving and t.misses == 0]
