import numpy as np

from boomber import geometry
from boomber.config import CameraConfig


def test_projection_roundtrip():
    cam = CameraConfig()
    R, C = geometry.build_extrinsic(cam)
    for p_arm in [np.array([0.4, 0.05, 0.5]), np.array([0.2, -0.3, 0.8]), np.array([0.6, 0.2, 0.9])]:
        p_cam = geometry.arm_to_camera(p_arm, R, C)
        u, v = geometry.project(p_cam, cam.K)
        p_cam2 = geometry.backproject(u, v, p_cam[2], cam.K)
        p_arm2 = geometry.camera_to_arm(p_cam2, R, C)
        assert np.linalg.norm(p_arm - p_arm2) < 1e-9


def test_bearing():
    assert abs(geometry.bearing_deg([1, 0, 0]) - 0.0) < 1e-9
    assert abs(geometry.bearing_deg([1, 1, 0]) - 45.0) < 1e-9
    assert abs(geometry.bearing_deg([0, 1, 0]) - 90.0) < 1e-9
    assert abs(geometry.bearing_deg([1, -1, 0]) + 45.0) < 1e-9


def test_look_at_centers_target():
    eye = np.array([0.0, 0.5, 0.4])
    target = np.array([0.5, 0.0, 0.2])
    R = geometry.look_at_rotation(eye, target)
    p_cam = R @ (target - eye)
    # target should sit on the optical axis: x≈0, y≈0, z>0
    assert abs(p_cam[0]) < 1e-9 and abs(p_cam[1]) < 1e-9 and p_cam[2] > 0
    # R must be a proper rotation
    assert np.allclose(R @ R.T, np.eye(3), atol=1e-9)
    assert abs(np.linalg.det(R) - 1.0) < 1e-9
