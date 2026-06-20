"""Shared data contracts for the Boomber pipeline.

These dataclasses are the *only* interface between modules. Every module consumes
and/or produces these types, so they must stay stable. Coordinate frames:

* **Image frame** — pixels, origin top-left, ``u`` rightwards, ``v`` downwards.
* **Camera frame** — metres, optical convention: ``x`` right, ``y`` down, ``z`` forward
  (into the scene along the optical axis).
* **Arm frame** — metres, origin at the SO-101 base rotation axis: ``x`` forward (the
  direction the arm faces at ``turn_to = 0``), ``y`` left, ``z`` up.

``turn_to`` (base yaw) is measured in the arm frame's horizontal (x, y) plane:
``turn_to_deg = degrees(atan2(y, x))``. ``0`` = facing forward (home), positive = turning
left (counter-clockwise seen from above).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

# A 3-vector, shape (3,), dtype float. Aliased for readability in signatures.
Vec3 = np.ndarray


def now() -> float:
    """Monotonic timestamp in seconds. Use this everywhere for timing/ordering."""
    return time.monotonic()


@dataclass
class Detection:
    """A single-frame 2D detection of the target in image space."""

    u: float  # bbox-centre x, pixels
    v: float  # bbox-centre y, pixels
    width: float  # bbox width, pixels
    height: float  # bbox height, pixels
    confidence: float  # detector confidence in [0, 1]
    timestamp: float  # capture time, seconds (from ``now()``)
    track_id: int | None = None
    class_name: str | None = None

    @property
    def center(self) -> tuple[float, float]:
        return (self.u, self.v)

    @property
    def pixel_diameter(self) -> float:
        """Mean bbox side in pixels — the apparent size used for known-size depth."""
        return 0.5 * (self.width + self.height)


@dataclass
class Observation3D:
    """Target position resolved into the arm frame (metres) at one instant."""

    position: Vec3  # (3,) arm-frame metres
    timestamp: float
    confidence: float = 1.0


@dataclass
class TrackState:
    """Smoothed kinematic estimate of the target in the arm frame.

    ``velocity`` and ``acceleration`` are the quantities the spec asks the detector to
    produce; they fall out of the constant-acceleration Kalman filter directly.
    """

    position: Vec3  # (3,) m
    velocity: Vec3  # (3,) m/s
    acceleration: Vec3  # (3,) m/s^2
    timestamp: float
    covariance: np.ndarray | None = None  # (9, 9) state covariance, optional

    @property
    def speed(self) -> float:
        return float(np.linalg.norm(self.velocity))


@dataclass
class Trajectory:
    """A sampled prediction of the target's future path in the arm frame."""

    times: np.ndarray  # (N,) absolute timestamps (seconds)
    positions: np.ndarray  # (N, 3) arm-frame metres, aligned with ``times``

    def position_at(self, t: float) -> Vec3:
        """Linear-interpolate the predicted position at absolute time ``t``."""
        if len(self.times) == 0:
            raise ValueError("empty trajectory")
        x = np.interp(t, self.times, self.positions[:, 0])
        y = np.interp(t, self.times, self.positions[:, 1])
        z = np.interp(t, self.times, self.positions[:, 2])
        return np.array([x, y, z], dtype=float)


@dataclass
class InterceptSolution:
    """The targeting answer handed to the arm each cycle."""

    feasible: bool
    turn_to_deg: float = 0.0  # base-yaw command, 0 = home/forward
    elevation_deg: float = 0.0  # tilt hint toward the intercept point
    intercept_point: Vec3 | None = None  # arm-frame point where ammo meets target
    intercept_time: float | None = None  # absolute time of intercept
    throw_time: float | None = None  # absolute time to trigger release
    launch_speed: float = 0.0  # required projectile launch speed (m/s)
    reason: str = ""  # explanation when ``feasible`` is False


@dataclass
class ArmState:
    """Reported state of an :class:`~boomber.arm.driver.ArmDriver`."""

    base_yaw_deg: float = 0.0
    is_aiming: bool = False
    last_throw_time: float | None = None
    joints: dict[str, float] = field(default_factory=dict)
