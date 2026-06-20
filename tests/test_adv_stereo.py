"""Tests for boomber.advanced.stereo_depth — multi-view DLT triangulation."""

from __future__ import annotations

import numpy as np
import pytest

from boomber import geometry
from boomber.config import CameraConfig
from boomber.depth import DepthEstimator
from boomber.synthetic import SyntheticBallisticTarget, SyntheticDetector
from boomber.types import Detection
from boomber.advanced.contracts import CameraView, DepthBackend
from boomber.advanced import stereo_depth
from boomber.advanced.stereo_depth import (
    StereoDepthEstimator,
    triangulate,
    triangulate_detections,
)


def _make_view(eye, look_at, cam: CameraConfig, name: str = "cam") -> CameraView:
    """Build a CameraView positioned at ``eye`` looking toward ``look_at``."""
    R = geometry.look_at_rotation(np.asarray(eye, float), np.asarray(look_at, float))
    return CameraView(K=cam.K, R=R, C=np.asarray(eye, float), name=name)


def _project(view: CameraView, p_arm) -> tuple[float, float]:
    """Project an arm-frame point through a CameraView's projection matrix to pixels."""
    p_h = np.append(np.asarray(p_arm, float).reshape(3), 1.0)
    x = view.P @ p_h
    assert x[2] > 0, "point projected behind camera"
    return float(x[0] / x[2]), float(x[1] / x[2])


def test_two_view_triangulation_recovers_point():
    """Project a known point into two synthetic cameras, triangulate, recover < 1e-4."""
    cam = CameraConfig()
    scene_center = np.array([0.35, 0.0, 0.25])
    v1 = _make_view([0.1, 0.7, 0.45], scene_center, cam, "left")
    v2 = _make_view([0.1, -0.7, 0.40], scene_center, cam, "right")

    for p_true in [
        np.array([0.35, -0.2, 0.25]),
        np.array([0.30, 0.10, 0.40]),
        np.array([0.45, 0.0, 0.15]),
    ]:
        px1 = _project(v1, p_true)
        px2 = _project(v2, p_true)
        p_est = triangulate([v1, v2], [px1, px2])
        assert np.linalg.norm(p_est - p_true) < 1e-4


def test_view_pixel_projection_matrix_matches_geometry():
    """CameraView.P projection agrees with the core geometry arm->cam->pixel chain."""
    cam = CameraConfig()
    view = _make_view([0.0, 0.5, 0.4], [0.5, 0.0, 0.2], cam)
    p_arm = np.array([0.4, 0.05, 0.3])
    p_cam = geometry.arm_to_camera(p_arm, view.R, view.C)
    u_g, v_g = geometry.project(p_cam, cam.K)
    u_p, v_p = _project(view, p_arm)
    assert abs(u_g - u_p) < 1e-9 and abs(v_g - v_p) < 1e-9


def test_multi_view_triangulation_three_cameras():
    """Three views over-determine the system; DLT still recovers the point."""
    cam = CameraConfig()
    center = np.array([0.35, 0.0, 0.25])
    views = [
        _make_view([0.1, 0.7, 0.45], center, cam, "a"),
        _make_view([0.1, -0.7, 0.40], center, cam, "b"),
        _make_view([0.7, 0.0, 0.6], center, cam, "c"),
    ]
    p_true = np.array([0.33, -0.05, 0.28])
    pixels = [_project(v, p_true) for v in views]
    p_est = triangulate(views, pixels)
    assert np.linalg.norm(p_est - p_true) < 1e-4


def test_triangulate_detections_returns_observation():
    """triangulate_detections recovers position; confidence = min, ts from dets."""
    cam = CameraConfig()
    center = np.array([0.35, 0.0, 0.25])
    v1 = _make_view([0.1, 0.7, 0.45], center, cam, "left")
    v2 = _make_view([0.1, -0.7, 0.40], center, cam, "right")
    p_true = np.array([0.30, 0.05, 0.30])
    u1, vv1 = _project(v1, p_true)
    u2, vv2 = _project(v2, p_true)
    d1 = Detection(u=u1, v=vv1, width=20, height=20, confidence=0.9, timestamp=1.5)
    d2 = Detection(u=u2, v=vv2, width=20, height=20, confidence=0.7, timestamp=1.4)

    obs = triangulate_detections([v1, v2], [d1, d2], cam)
    assert np.linalg.norm(obs.position - p_true) < 1e-4
    assert obs.confidence == pytest.approx(0.7)
    assert obs.timestamp == pytest.approx(1.4)


def test_stereo_estimator_locate_stereo_matches_truth():
    cam = CameraConfig()
    center = np.array([0.35, 0.0, 0.25])
    v1 = _make_view([0.1, 0.7, 0.45], center, cam, "left")
    v2 = _make_view([0.1, -0.7, 0.40], center, cam, "right")
    est = StereoDepthEstimator([v1, v2], cam)

    p_true = np.array([0.40, -0.10, 0.20])
    u1, vv1 = _project(v1, p_true)
    u2, vv2 = _project(v2, p_true)
    d1 = Detection(u=u1, v=vv1, width=20, height=20, confidence=1.0, timestamp=0.0)
    d2 = Detection(u=u2, v=vv2, width=20, height=20, confidence=1.0, timestamp=0.0)

    obs = est.locate_stereo([d1, d2])
    assert np.linalg.norm(obs.position - p_true) < 1e-4


def test_stereo_estimator_single_view_fallback_matches_core_depth():
    """locate() must match the core DepthEstimator on the primary view (known-size)."""
    cam = CameraConfig()
    eye = np.array([0.1, 0.7, 0.45])
    R = geometry.look_at_rotation(eye, np.array([0.35, 0.0, 0.25]))
    view = CameraView(K=cam.K, R=R, C=eye, name="primary")
    est = StereoDepthEstimator([view], cam)

    target = SyntheticBallisticTarget(p0=np.array([0.35, -0.2, 0.25]), v0=np.zeros(3), g=0.0)
    det_maker = SyntheticDetector(target, cam, R=R, C=eye, pixel_noise_std=0.0)
    det = det_maker.detect(None, 0.0)
    assert det is not None

    core = DepthEstimator(cam, R=R, C=eye)
    obs = est.locate(det)
    obs_core = core.locate(det)
    assert np.allclose(obs.position, obs_core.position, atol=1e-9)
    # And it actually recovers the (static) truth via known-size depth.
    assert np.linalg.norm(obs.position - target.position_at(0.0)) < 1e-6


def test_reprojection_error_zero_for_true_point():
    cam = CameraConfig()
    center = np.array([0.35, 0.0, 0.25])
    v1 = _make_view([0.1, 0.7, 0.45], center, cam, "left")
    v2 = _make_view([0.1, -0.7, 0.40], center, cam, "right")
    est = StereoDepthEstimator([v1, v2], cam)
    p_true = np.array([0.33, 0.02, 0.27])
    pixels = [_project(v1, p_true), _project(v2, p_true)]
    assert est.reprojection_error(p_true, pixels) < 1e-6
    # A clearly wrong point should have a large reprojection error.
    assert est.reprojection_error(p_true + np.array([0.2, 0.2, 0.0]), pixels) > 1.0


def test_triangulate_length_mismatch_raises():
    cam = CameraConfig()
    v1 = _make_view([0.1, 0.7, 0.45], [0.35, 0.0, 0.25], cam)
    v2 = _make_view([0.1, -0.7, 0.40], [0.35, 0.0, 0.25], cam)
    with pytest.raises(ValueError):
        triangulate([v1, v2], [(100.0, 100.0)])  # 2 views, 1 pixel
    with pytest.raises(ValueError):
        triangulate([v1], [(100.0, 100.0)])  # fewer than 2 views


def test_stereo_estimator_satisfies_depth_backend_protocol():
    cam = CameraConfig()
    view = _make_view([0.1, 0.7, 0.45], [0.35, 0.0, 0.25], cam)
    est = StereoDepthEstimator([view], cam)
    assert isinstance(est, DepthBackend)


def test_module_import_is_safe():
    """Importing the module must not pull in heavy/optional deps at top level."""
    assert hasattr(stereo_depth, "triangulate")
    assert hasattr(stereo_depth, "StereoDepthEstimator")
