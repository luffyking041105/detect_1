# Constant velocity KF on the box centre: state [cx, cy, vx, vy].
# w/h are not in the state, at ~16 px they are mostly noise.
import numpy as np


class KalmanCV:
    # transition for dt = 1 frame
    F = np.array([[1, 0, 1, 0],
                  [0, 1, 0, 1],
                  [0, 0, 1, 0],
                  [0, 0, 0, 1]], dtype=np.float64)
    H = np.array([[1, 0, 0, 0],
                  [0, 1, 0, 0]], dtype=np.float64)

    def __init__(self, cx, cy, size, accel_std=1.5, init_vel_std=6.0):
        self.x = np.array([cx, cy, 0.0, 0.0])
        r = self.meas_std(size) ** 2
        # unknown velocity at birth -> wide. 3 sigma = 18 px/frame (p90 speed is ~6)
        self.P = np.diag([r, r, init_vel_std ** 2, init_vel_std ** 2])

        # white-noise acceleration model (per axis), dt = 1
        q = accel_std ** 2
        Q1 = q * np.array([[0.25, 0.5],
                           [0.5, 1.0]])
        self.Q = np.zeros((4, 4))
        self.Q[np.ix_([0, 2], [0, 2])] = Q1
        self.Q[np.ix_([1, 3], [1, 3])] = Q1

    @staticmethod
    def meas_std(size):
        # centre localisation error grows with box size; ~2 px for a 15 px bike
        return 0.5 + 0.1 * size

    def predict(self):
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q

    def innovation(self, size):
        """Predicted measurement and its covariance S (2x2)."""
        R = np.eye(2) * self.meas_std(size) ** 2
        S = self.H @ self.P @ self.H.T + R
        return self.x[:2].copy(), S

    def update(self, z, size):
        z_pred, S = self.innovation(size)
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ (np.asarray(z, dtype=np.float64) - z_pred)
        self.P = (np.eye(4) - K @ self.H) @ self.P

    def warp(self, A):
        # camera motion: position gets the full affine, velocity only the linear part
        M = A[:, :2]
        t = A[:, 2]
        self.x[:2] = M @ self.x[:2] + t
        self.x[2:] = M @ self.x[2:]
        T = np.zeros((4, 4))
        T[:2, :2] = M
        T[2:, 2:] = M
        self.P = T @ self.P @ T.T
