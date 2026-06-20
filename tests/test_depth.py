import numpy as np

from boomber import geometry
from boomber.config import CameraConfig
from boomber.depth import DepthEstimator
from boomber.synthetic import SyntheticBallisticTarget, SyntheticDetector


def test_known_size_depth_recovers_position():
    """Project a known 3D point to a detection, then recover it via known-size depth."""
    cam = CameraConfig()
    eye = np.array([0.1, 0.7, 0.45])
    R = geometry.look_at_rotation(eye, np.array([0.35, 0.0, 0.25]))
    C = eye

    target = SyntheticBallisticTarget(p0=np.array([0.35, -0.2, 0.25]), v0=np.zeros(3), g=0.0)
    det_maker = SyntheticDetector(target, cam, R=R, C=C, pixel_noise_std=0.0)
    depth = DepthEstimator(cam, R=R, C=C)

    det = det_maker.detect(None, 0.0)
    assert det is not None
    obs = depth.locate(det)
    truth = target.position_at(0.0)
    assert np.linalg.norm(obs.position - truth) < 1e-6


def test_depth_scales_with_apparent_size():
    cam = CameraConfig()
    R, C = geometry.build_extrinsic(cam)
    depth = DepthEstimator(cam, R=R, C=C)
    from boomber.types import Detection

    near = Detection(u=640, v=360, width=80, height=80, confidence=1.0, timestamp=0.0)
    far = Detection(u=640, v=360, width=20, height=20, confidence=1.0, timestamp=0.0)
    assert depth.camera_depth(far) > depth.camera_depth(near)
    # 4x smaller apparent size => ~4x further
    assert abs(depth.camera_depth(far) / depth.camera_depth(near) - 4.0) < 1e-6
