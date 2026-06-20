"""Forward-simulate the target's future path from a :class:`TrackState`.

For a flying ball, gravity dominates, so the default model is ballistic: keep the estimated
velocity but force acceleration to ``[0, 0, -g]``. ``measured`` uses the Kalman-estimated
acceleration as-is; ``constant_velocity`` ignores acceleration.
"""

from __future__ import annotations

import numpy as np

from boomber.synthetic import gravity_vector
from boomber.types import TrackState, Trajectory, Vec3


def _accel_for_mode(state: TrackState, mode: str, gravity: float) -> np.ndarray:
    if mode == "gravity":
        return gravity_vector(gravity)
    if mode == "measured":
        return np.asarray(state.acceleration, float)
    if mode == "constant_velocity":
        return np.zeros(3)
    raise ValueError(f"unknown predict mode: {mode!r}")


def position_at(
    state: TrackState, t: float, mode: str = "gravity", gravity: float = 9.81
) -> Vec3:
    """Predicted arm-frame position at absolute time ``t``."""
    a = _accel_for_mode(state, mode, gravity)
    dt = t - state.timestamp
    p0 = np.asarray(state.position, float)
    v0 = np.asarray(state.velocity, float)
    return p0 + v0 * dt + 0.5 * a * dt * dt


def predict_trajectory(
    state: TrackState,
    horizon_s: float,
    dt: float = 0.02,
    mode: str = "gravity",
    gravity: float = 9.81,
) -> Trajectory:
    """Sample the predicted path from ``state.timestamp`` to ``+horizon_s``."""
    a = _accel_for_mode(state, mode, gravity)
    p0 = np.asarray(state.position, float)
    v0 = np.asarray(state.velocity, float)
    n = max(2, int(round(horizon_s / dt)) + 1)
    taus = np.linspace(0.0, horizon_s, n)
    positions = p0[None, :] + np.outer(taus, v0) + 0.5 * np.outer(taus**2, a)
    times = state.timestamp + taus
    return Trajectory(times=times, positions=positions)
