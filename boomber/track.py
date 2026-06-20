"""Constant-acceleration Kalman filter over 3D position.

State is ``[x, y, z, vx, vy, vz, ax, ay, az]`` (arm frame). Each :class:`Observation3D`
measures position only; the filter recovers smoothed velocity and acceleration — exactly
the quantities the detector spec must output. ``dt`` is taken from the observation
timestamps, so irregular frame intervals are handled correctly.
"""

from __future__ import annotations

import numpy as np

from boomber.types import Observation3D, TrackState


def _transition(dt: float) -> np.ndarray:
    """9x9 constant-acceleration state-transition for timestep ``dt``."""
    F = np.eye(9)
    for i in range(3):  # x,y,z blocks
        F[i, i + 3] = dt
        F[i, i + 6] = 0.5 * dt * dt
        F[i + 3, i + 6] = dt
    return F


def _process_noise(dt: float, q: float) -> np.ndarray:
    """Discrete white-noise-acceleration-jerk process covariance (block per axis)."""
    Q = np.zeros((9, 9))
    dt2 = dt * dt
    dt3 = dt2 * dt
    dt4 = dt3 * dt
    dt5 = dt4 * dt
    # Per-axis [pos, vel, acc] block driven by jerk variance q.
    block = np.array(
        [
            [dt5 / 20.0, dt4 / 8.0, dt3 / 6.0],
            [dt4 / 8.0, dt3 / 3.0, dt2 / 2.0],
            [dt3 / 6.0, dt2 / 2.0, dt],
        ]
    )
    for axis in range(3):
        idx = [axis, axis + 3, axis + 6]
        Q[np.ix_(idx, idx)] = block * q
    return Q


class TargetTracker:
    """9-state constant-acceleration Kalman filter for a single target."""

    def __init__(
        self,
        process_jerk_var: float = 200.0,
        measurement_var: float = 1e-3,
        max_dt: float = 0.5,
        initial_pos_var: float = 0.1,
        initial_vel_var: float = 10.0,
        initial_acc_var: float = 100.0,
    ):
        self.q = float(process_jerk_var)
        self.r = float(measurement_var)
        self.max_dt = float(max_dt)
        self._p0 = (initial_pos_var, initial_vel_var, initial_acc_var)

        self.x: np.ndarray | None = None  # (9,) state mean
        self.P: np.ndarray | None = None  # (9,9) covariance
        self._last_t: float | None = None

        # Measurement matrix: observe position only.
        self.H = np.zeros((3, 9))
        self.H[0, 0] = self.H[1, 1] = self.H[2, 2] = 1.0
        self.R = np.eye(3) * self.r

    @property
    def initialized(self) -> bool:
        return self.x is not None

    def reset(self) -> None:
        self.x = None
        self.P = None
        self._last_t = None

    def _init_state(self, obs: Observation3D) -> TrackState:
        self.x = np.zeros(9)
        self.x[0:3] = np.asarray(obs.position, float)
        pv, vv, av = self._p0
        self.P = np.diag([pv, pv, pv, vv, vv, vv, av, av, av]).astype(float)
        self._last_t = obs.timestamp
        return self._current_state()

    def update(self, obs: Observation3D) -> TrackState:
        """Predict to ``obs.timestamp`` then correct with the measured position."""
        if not self.initialized:
            return self._init_state(obs)

        dt = obs.timestamp - self._last_t
        if dt <= 0:
            # Out-of-order / duplicate timestamp: correct in place without predicting.
            dt = 0.0
        elif dt > self.max_dt:
            # Long gap (lost track): reset rather than extrapolate wildly.
            return self._init_state(obs)

        if dt > 0:
            F = _transition(dt)
            self.x = F @ self.x
            self.P = F @ self.P @ F.T + _process_noise(dt, self.q)

        z = np.asarray(obs.position, float)
        y = z - self.H @ self.x  # innovation
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        self.P = (np.eye(9) - K @ self.H) @ self.P
        self._last_t = obs.timestamp
        return self._current_state()

    def _current_state(self) -> TrackState:
        assert self.x is not None and self._last_t is not None
        return TrackState(
            position=self.x[0:3].copy(),
            velocity=self.x[3:6].copy(),
            acceleration=self.x[6:9].copy(),
            timestamp=self._last_t,
            covariance=self.P.copy() if self.P is not None else None,
        )
