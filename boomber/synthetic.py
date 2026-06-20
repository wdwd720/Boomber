"""Synthetic target + camera for hardware-free development and testing.

This is the verification backbone: a known ballistic target is projected through the same
pinhole/extrinsic math the real pipeline uses (:mod:`boomber.geometry`), producing
:class:`Detection` objects. Feeding these through depth -> track -> predict -> intercept
exercises the entire "brain" deterministically, with no iPhone, YOLO, or SO-101.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from boomber import geometry
from boomber.config import CameraConfig
from boomber.types import Detection, Vec3


def gravity_vector(g: float) -> np.ndarray:
    """Acceleration vector in the arm frame (gravity pulls along -z)."""
    return np.array([0.0, 0.0, -g], dtype=float)


def ballistic_position(p0: Vec3, v0: Vec3, t: float, g: float = 9.81) -> Vec3:
    """Position of a freely-falling projectile at time ``t`` (arm frame)."""
    p0 = np.asarray(p0, float)
    v0 = np.asarray(v0, float)
    return p0 + v0 * t + 0.5 * gravity_vector(g) * (t**2)


@dataclass
class SyntheticBallisticTarget:
    """Ground-truth target following ``p0 + v0 t + 1/2 g t^2`` in the arm frame."""

    p0: Vec3
    v0: Vec3
    g: float = 9.81
    t0: float = 0.0  # absolute time at which the target is at p0

    def position_at(self, t: float) -> Vec3:
        return ballistic_position(self.p0, self.v0, t - self.t0, self.g)

    def velocity_at(self, t: float) -> Vec3:
        return np.asarray(self.v0, float) + gravity_vector(self.g) * (t - self.t0)


class SyntheticFrameSource:
    """A :class:`~boomber.interfaces.FrameSource` on a deterministic virtual clock.

    ``read()`` returns ``(timestamp, None)`` and raises :class:`StopIteration` once the
    fixed number of frames is exhausted, so tests run fast and repeatably.
    """

    def __init__(self, fps: float = 30.0, duration_s: float = 1.2, start_time: float = 0.0):
        self.fps = float(fps)
        self._dt = 1.0 / self.fps
        self._n = int(round(duration_s * self.fps))
        self._i = 0
        self._start = float(start_time)

    def read(self) -> tuple[float, Optional[np.ndarray]]:
        if self._i >= self._n:
            raise StopIteration
        t = self._start + self._i * self._dt
        self._i += 1
        return t, None

    def close(self) -> None:  # nothing to release
        pass


class SyntheticDetector:
    """A :class:`~boomber.interfaces.Detector` that projects ground truth into pixels.

    Ignores the (``None``) frame and, given the timestamp, projects the target's true
    position through the camera model with optional Gaussian pixel noise.
    """

    def __init__(
        self,
        target: SyntheticBallisticTarget,
        camera: CameraConfig,
        R: np.ndarray | None = None,
        C: np.ndarray | None = None,
        pixel_noise_std: float = 1.0,
        seed: int = 0,
        miss_prob: float = 0.0,
    ):
        self.target = target
        self.camera = camera
        if R is None or C is None:
            R, C = geometry.build_extrinsic(camera)
        self.R = R
        self.C = C
        self.K = camera.K
        self.pixel_noise_std = pixel_noise_std
        self.miss_prob = miss_prob
        self._rng = np.random.default_rng(seed)

    def detect(self, frame, timestamp: float) -> Optional[Detection]:
        if self.miss_prob and self._rng.random() < self.miss_prob:
            return None
        p_arm = self.target.position_at(timestamp)
        p_cam = geometry.arm_to_camera(p_arm, self.R, self.C)
        if p_cam[2] <= 1e-6:  # behind the camera
            return None
        u, v = geometry.project(p_cam, self.K)
        diam = self.K[0, 0] * self.camera.ball_diameter_m / p_cam[2]
        if self.pixel_noise_std:
            u += self._rng.normal(0, self.pixel_noise_std)
            v += self._rng.normal(0, self.pixel_noise_std)
        # ignore detections well outside the image
        if not (-diam <= u <= self.camera.width + diam and -diam <= v <= self.camera.height + diam):
            return None
        return Detection(
            u=u,
            v=v,
            width=diam,
            height=diam,
            confidence=0.95,
            timestamp=timestamp,
            track_id=1,
            class_name=self.camera.target_classes[0] if self.camera.target_classes else "ball",
        )


@dataclass
class DemoScene:
    """Bundle returned by :func:`default_demo_scene` for ``--source synthetic``."""

    source: SyntheticFrameSource
    detector: SyntheticDetector
    target: SyntheticBallisticTarget
    camera: CameraConfig


def default_demo_scene(
    camera: CameraConfig | None = None,
    fps: float = 30.0,
    duration_s: float = 1.2,
    seed: int = 0,
) -> DemoScene:
    """A sensible default: a ball arcs across the front of the arm, viewed from the side.

    The camera is positioned to the left and above, looking at the scene centre, so the
    target sweeps through a range of bearings (good for exercising yaw tracking).
    """
    if camera is None:
        camera = CameraConfig()

    # Camera to the left/up, looking at the region in front of the arm.
    eye = np.array([0.1, 0.7, 0.45])
    scene_center = np.array([0.35, 0.0, 0.25])
    R = geometry.look_at_rotation(eye, scene_center)
    C = eye

    # Ball lobbed across the front so it arcs through the arm's reachable zone: starts
    # front-right-low, drifts left, rises then falls. Tuned so a feasible throw window
    # exists for the default config (see tests/ and the realism caveats in the plan).
    target = SyntheticBallisticTarget(
        p0=np.array([0.22, -0.28, 0.12]),
        v0=np.array([0.05, 0.50, 1.70]),
        g=camera_gravity(),
        t0=0.0,
    )
    source = SyntheticFrameSource(fps=fps, duration_s=duration_s, start_time=0.0)
    detector = SyntheticDetector(target, camera, R=R, C=C, pixel_noise_std=1.0, seed=seed)
    return DemoScene(source=source, detector=detector, target=target, camera=camera)


def camera_gravity() -> float:
    return 9.81
