import numpy as np

from boomber.arm.sim_driver import SimDriver
from boomber.config import AppConfig
from boomber.depth import DepthEstimator
from boomber.pipeline import TargetingPipeline
from boomber.synthetic import default_demo_scene


def _build():
    cfg = AppConfig()
    scene = default_demo_scene(cfg.camera, fps=cfg.camera.fps, duration_s=1.2)
    depth = DepthEstimator(cfg.camera, R=scene.detector.R, C=scene.detector.C)
    driver = SimDriver(cfg.arm, render=False)
    driver.connect()
    driver.home()
    pipe = TargetingPipeline(
        source=scene.source, detector=scene.detector, depth=depth, driver=driver, cfg=cfg
    )
    return cfg, scene, driver, pipe


def test_pipeline_runs_and_tracks():
    cfg, scene, driver, pipe = _build()
    history = pipe.run()
    dets = [r for r in history if r.detection is not None]
    assert len(dets) >= 5, f"too few detections: {len(dets)}"

    # The reconstructed 3D track must match ground truth at the last detection.
    last = dets[-1]
    truth_p = scene.target.position_at(last.timestamp)
    truth_v = scene.target.velocity_at(last.timestamp)
    assert np.linalg.norm(last.state.position - truth_p) < 0.03, (
        f"pos err {np.linalg.norm(last.state.position - truth_p):.3f}"
    )
    assert np.linalg.norm(last.state.velocity - truth_v) < 0.6, (
        f"vel err {np.linalg.norm(last.state.velocity - truth_v):.3f}"
    )


def test_pipeline_aims_within_limits():
    cfg, scene, driver, pipe = _build()
    pipe.run()
    assert len(driver.aim_history) >= 5
    for _, bearing in driver.aim_history:
        pan = cfg.arm.pan_command(bearing)
        assert cfg.arm.pan_min_deg - 1e-6 <= pan <= cfg.arm.pan_max_deg + 1e-6


def test_reconstructed_bearing_matches_truth():
    cfg, scene, driver, pipe = _build()
    history = pipe.run()
    dets = [r for r in history if r.detection is not None]
    last = dets[-1]
    from boomber import geometry

    true_bearing = geometry.bearing_deg(scene.target.position_at(last.timestamp))
    est_bearing = geometry.bearing_deg(last.state.position)
    assert abs(true_bearing - est_bearing) < 3.0, (
        f"bearing: est {est_bearing:.1f} vs true {true_bearing:.1f}"
    )
