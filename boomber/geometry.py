"""Camera/arm coordinate transforms and pinhole projection.

Single source of truth for the geometry shared by :mod:`boomber.depth` (pixel -> 3D),
:mod:`boomber.synthetic` (3D -> pixel, for tests), and the intercept bearing math.

Conventions (see :mod:`boomber.types`): arm frame is x-forward / y-left / z-up; camera
frame is the optical convention x-right / y-down / z-forward. The extrinsic is the pose of
the camera in the arm frame: rotation ``R`` (arm -> camera) and centre ``C`` (camera
position in arm frame), so::

    p_cam = R @ (p_arm - C)
    p_arm = R.T @ p_cam + C
"""

from __future__ import annotations

import numpy as np

from boomber.config import CameraConfig
from boomber.types import Vec3


def euler_xyz_to_matrix(roll_deg: float, pitch_deg: float, yaw_deg: float) -> np.ndarray:
    """Intrinsic XYZ Euler angles (degrees) -> 3x3 rotation matrix (arm -> camera)."""
    r, p, y = np.radians([roll_deg, pitch_deg, yaw_deg])
    cx, sx = np.cos(r), np.sin(r)
    cy, sy = np.cos(p), np.sin(p)
    cz, sz = np.cos(y), np.sin(y)
    rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return rx @ ry @ rz


def look_at_rotation(eye: Vec3, target: Vec3, up: Vec3 | None = None) -> np.ndarray:
    """Rotation (arm -> camera) for a camera at ``eye`` looking toward ``target``.

    Returns ``R`` such that ``p_cam = R @ (p_arm - eye)`` places ``target`` on the optical
    axis. ``up`` defaults to arm +z.
    """
    if up is None:
        up = np.array([0.0, 0.0, 1.0])
    eye = np.asarray(eye, float)
    target = np.asarray(target, float)
    up = np.asarray(up, float)

    f = target - eye
    n = np.linalg.norm(f)
    if n < 1e-9:
        raise ValueError("eye and target coincide")
    f = f / n  # optical axis (camera +z)
    right = np.cross(f, up)
    rn = np.linalg.norm(right)
    if rn < 1e-9:  # looking straight along up; pick an arbitrary right
        right = np.cross(f, np.array([1.0, 0.0, 0.0]))
        rn = np.linalg.norm(right)
    right = right / rn  # camera +x
    down = np.cross(f, right)  # camera +y
    return np.vstack([right, down, f])  # rows are camera axes in arm coords


def build_extrinsic(camera: CameraConfig) -> tuple[np.ndarray, np.ndarray]:
    """(R, C) from a :class:`CameraConfig`: R = euler(arm->cam), C = camera centre."""
    R = euler_xyz_to_matrix(*camera.cam_euler_deg)
    C = np.asarray(camera.cam_translation_m, float)
    return R, C


def arm_to_camera(p_arm: Vec3, R: np.ndarray, C: np.ndarray) -> Vec3:
    return R @ (np.asarray(p_arm, float) - C)


def camera_to_arm(p_cam: Vec3, R: np.ndarray, C: np.ndarray) -> Vec3:
    return R.T @ np.asarray(p_cam, float) + C


def project(p_cam: Vec3, K: np.ndarray) -> tuple[float, float]:
    """Pinhole-project a camera-frame point to pixel (u, v). Requires z > 0."""
    x, y, z = p_cam
    if z <= 1e-9:
        raise ValueError("point is behind the camera (z <= 0)")
    u = K[0, 0] * x / z + K[0, 2]
    v = K[1, 1] * y / z + K[1, 2]
    return float(u), float(v)


def backproject(u: float, v: float, depth_z: float, K: np.ndarray) -> Vec3:
    """Pixel (u, v) at known camera-frame depth ``z`` -> camera-frame 3D point."""
    x = (u - K[0, 2]) * depth_z / K[0, 0]
    y = (v - K[1, 2]) * depth_z / K[1, 1]
    return np.array([x, y, depth_z], dtype=float)


def bearing_deg(p_arm: Vec3) -> float:
    """``turn_to`` for an arm-frame point: degrees(atan2(y, x)); 0 = forward."""
    p = np.asarray(p_arm, float)
    return float(np.degrees(np.arctan2(p[1], p[0])))


def elevation_deg(p_arm: Vec3) -> float:
    """Elevation angle above the arm's horizontal plane, degrees."""
    p = np.asarray(p_arm, float)
    horiz = float(np.hypot(p[0], p[1]))
    return float(np.degrees(np.arctan2(p[2], horiz)))
