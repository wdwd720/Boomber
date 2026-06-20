"""Turn a 2D :class:`Detection` into a 3D :class:`Observation3D` in the arm frame.

Primary method (single camera): **known-size pinhole**. The ball's true diameter ``D`` is
known, so its apparent pixel diameter ``d`` gives camera-frame depth ``z = fx * D / d``.
Back-projecting the pixel at that depth yields the camera-frame point, then the extrinsic
maps it into the arm frame.

A planar fallback (:meth:`DepthEstimator.locate_on_plane`) is provided for when the target
is constrained to a known plane and known-size depth is too noisy.
"""

from __future__ import annotations

import numpy as np

from boomber import geometry
from boomber.config import CameraConfig
from boomber.types import Detection, Observation3D, Vec3


class DepthEstimator:
    def __init__(
        self,
        camera: CameraConfig,
        R: np.ndarray | None = None,
        C: np.ndarray | None = None,
    ):
        self.camera = camera
        self.K = camera.K
        if R is None or C is None:
            R, C = geometry.build_extrinsic(camera)
        self.R = R
        self.C = C

    def camera_depth(self, det: Detection) -> float:
        """Camera-frame depth (z, metres) from apparent size: ``z = fx * D / d``."""
        d = det.pixel_diameter
        if d <= 1e-6:
            raise ValueError("non-positive pixel diameter")
        return float(self.K[0, 0] * self.camera.ball_diameter_m / d)

    def locate(self, det: Detection) -> Observation3D:
        """Known-size pinhole: :class:`Detection` -> arm-frame :class:`Observation3D`."""
        z = self.camera_depth(det)
        p_cam = geometry.backproject(det.u, det.v, z, self.K)
        p_arm = geometry.camera_to_arm(p_cam, self.R, self.C)
        # Confidence shrinks with apparent smallness (far/uncertain) — light heuristic.
        return Observation3D(position=p_arm, timestamp=det.timestamp, confidence=det.confidence)

    def locate_on_plane(
        self, det: Detection, plane_point: Vec3, plane_normal: Vec3
    ) -> Observation3D:
        """Fallback: intersect the pixel ray with a known plane in the arm frame.

        Use when the target moves in a known plane (e.g. a vertical plane at fixed
        distance) and the apparent-size depth is unreliable.
        """
        # Ray in camera frame through the pixel (z = 1), then into arm frame.
        ray_cam = geometry.backproject(det.u, det.v, 1.0, self.K)
        # Camera centre and ray direction in arm frame.
        origin = self.C
        direction = self.R.T @ ray_cam
        direction = direction / np.linalg.norm(direction)

        plane_point = np.asarray(plane_point, float)
        plane_normal = np.asarray(plane_normal, float)
        denom = float(direction @ plane_normal)
        if abs(denom) < 1e-9:
            raise ValueError("ray parallel to plane")
        s = float((plane_point - origin) @ plane_normal) / denom
        if s <= 0:
            raise ValueError("plane intersection behind the camera")
        p_arm = origin + s * direction
        return Observation3D(position=p_arm, timestamp=det.timestamp, confidence=det.confidence)
