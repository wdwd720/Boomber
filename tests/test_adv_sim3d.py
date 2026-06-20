"""Tests for boomber.advanced.sim3d.

Headless geometry (Scene3D) is exercised with numpy only; the matplotlib Viewer3D path is
guarded with ``pytest.importorskip`` so it is skipped in the minimal test env.
"""

from __future__ import annotations

import numpy as np
import pytest

from boomber.advanced.contracts import (
    CameraView,
    InterceptSolution,
    SessionFrame,
    TrackState,
    Trajectory,
)
from boomber.advanced import sim3d


def _track_state(pos, t=0.0) -> TrackState:
    return TrackState(
        position=np.asarray(pos, float),
        velocity=np.zeros(3),
        acceleration=np.zeros(3),
        timestamp=t,
    )


def test_import_is_safe_without_matplotlib():
    # Importing the module must never require matplotlib (lazy import contract).
    import importlib

    mod = importlib.import_module("boomber.advanced.sim3d")
    assert hasattr(mod, "Scene3D")
    assert hasattr(mod, "Viewer3D")


def test_empty_scene_bounds_collapse_to_base():
    scene = sim3d.Scene3D()
    assert scene.target_path is None
    assert scene.track_path is None
    lo, hi = scene.bounds()
    # With nothing added, bounds collapse to the base origin.
    assert np.allclose(lo, np.zeros(3))
    assert np.allclose(hi, np.zeros(3))
    assert np.allclose(scene.camera_centers, np.empty((0, 3)))
    assert scene.camera_centers.shape == (0, 3)


def test_add_points_build_arrays():
    scene = sim3d.Scene3D()
    truth = [[0.1, 0.0, 0.5], [0.2, 0.0, 0.6], [0.3, 0.0, 0.55]]
    est = [[0.11, 0.01, 0.49], [0.19, -0.01, 0.61]]
    for p in truth:
        scene.add_target_point(p)
    for p in est:
        scene.add_track_point(p)

    assert scene.target_path.shape == (3, 3)
    assert scene.track_path.shape == (2, 3)
    assert np.allclose(scene.target_path, np.array(truth, float))
    assert np.allclose(scene.track_path, np.array(est, float))


def test_camera_centers_from_views():
    K = np.eye(3)
    R = np.eye(3)
    views = [
        CameraView(K=K, R=R, C=np.array([0.0, 0.5, 0.3]), name="left"),
        CameraView(K=K, R=R, C=np.array([0.0, -0.5, 0.3]), name="right"),
    ]
    scene = sim3d.Scene3D(camera_views=views)
    cc = scene.camera_centers
    assert cc.shape == (2, 3)
    assert np.allclose(cc[0], [0.0, 0.5, 0.3])
    assert np.allclose(cc[1], [0.0, -0.5, 0.3])


def test_add_frame_pulls_state_and_solution():
    scene = sim3d.Scene3D()
    f1 = SessionFrame(
        timestamp=0.0,
        state=_track_state([0.1, 0.0, 0.5], t=0.0),
    )
    sol = InterceptSolution(
        feasible=True,
        turn_to_deg=10.0,
        elevation_deg=5.0,
        intercept_point=np.array([0.4, 0.05, 0.45]),
        intercept_time=0.3,
        throw_time=0.1,
        launch_speed=4.0,
    )
    f2 = SessionFrame(
        timestamp=0.1,
        state=_track_state([0.2, 0.0, 0.55], t=0.1),
        solution=sol,
    )
    scene.add_frame(f1)
    scene.add_frame(f2)

    # Track path accumulated both estimated positions.
    assert scene.track_path.shape == (2, 3)
    assert np.allclose(scene.track_path[0], [0.1, 0.0, 0.5])
    assert np.allclose(scene.track_path[1], [0.2, 0.0, 0.55])
    # Intercept point taken from the latest solution.
    assert np.allclose(scene.intercept_point, [0.4, 0.05, 0.45])


def test_add_frame_without_state_or_solution_is_noop():
    scene = sim3d.Scene3D()
    scene.add_frame(SessionFrame(timestamp=0.0))
    assert scene.track_path is None
    assert scene.intercept_point is None


def test_scene_from_session_builds_track_path():
    frames = [
        SessionFrame(timestamp=float(i) * 0.1, state=_track_state([0.1 * i, 0.0, 0.5], t=i * 0.1))
        for i in range(5)
    ]
    scene = sim3d.scene_from_session(frames)
    assert scene.track_path.shape == (5, 3)
    assert np.allclose(scene.track_path[:, 0], [0.0, 0.1, 0.2, 0.3, 0.4])


def test_bounds_enclose_all_drawable_points():
    scene = sim3d.Scene3D()
    scene.add_target_point([0.5, 0.0, 0.2])
    scene.add_track_point([-0.1, 0.3, 1.0])
    scene.intercept_point = np.array([0.4, -0.4, 0.0])
    scene.camera_views = [CameraView(K=np.eye(3), R=np.eye(3), C=np.array([0.0, 0.6, 0.3]))]
    # Predicted arc with a high apex.
    times = np.linspace(0.0, 0.4, 5)
    positions = np.column_stack([
        np.linspace(0.0, 0.5, 5),
        np.zeros(5),
        np.array([0.5, 0.7, 0.8, 0.7, 0.5]),
    ])
    scene.trajectory = Trajectory(times=times, positions=positions)

    lo, hi = scene.bounds()
    # min/max should span every contributing coordinate, including the base origin.
    assert lo[0] <= -0.1 and hi[0] >= 0.5
    assert lo[1] <= -0.4 and hi[1] >= 0.6
    assert lo[2] <= 0.0 and hi[2] >= 0.8
    # The base (origin) must be inside the bounds.
    assert np.all(lo <= 0.0) and np.all(hi >= 0.0)


def test_session_frame_roundtrip_into_scene():
    # Round-trip a frame through SessionFrame.to_dict/from_dict and confirm the scene matches.
    sol = InterceptSolution(
        feasible=True,
        turn_to_deg=12.0,
        elevation_deg=3.0,
        intercept_point=np.array([0.35, 0.02, 0.4]),
        intercept_time=0.25,
        throw_time=0.1,
        launch_speed=4.0,
    )
    frame = SessionFrame(
        timestamp=0.2,
        state=_track_state([0.25, 0.01, 0.52], t=0.2),
        solution=sol,
        threw=True,
    )
    rebuilt = SessionFrame.from_dict(frame.to_dict())
    scene = sim3d.scene_from_session([rebuilt])
    assert scene.track_path.shape == (1, 3)
    assert np.allclose(scene.track_path[0], [0.25, 0.01, 0.52])
    assert np.allclose(scene.intercept_point, [0.35, 0.02, 0.4])


def test_viewer_render_smoke():
    # Only runs where matplotlib is installed; otherwise skipped.
    pytest.importorskip("matplotlib")
    import matplotlib

    matplotlib.use("Agg")  # headless backend, no display required

    scene = sim3d.Scene3D()
    scene.add_target_point([0.1, 0.0, 0.5])
    scene.add_target_point([0.3, 0.0, 0.6])
    scene.add_track_point([0.12, 0.0, 0.49])
    scene.intercept_point = np.array([0.4, 0.0, 0.45])
    scene.camera_views = [CameraView(K=np.eye(3), R=np.eye(3), C=np.array([0.0, 0.5, 0.3]))]

    viewer = sim3d.Viewer3D(scene)
    ax = viewer.render()
    assert ax is not None
    # Axis labels should be populated.
    assert "x" in ax.get_xlabel().lower()
    import matplotlib.pyplot as plt

    plt.close(ax.figure)
