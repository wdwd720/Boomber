"""CLI entrypoint: wire a source + detector + arm driver into the pipeline and run it.

Examples
--------
Hardware-free demo (synthetic ball, simulated turret)::

    python -m boomber.main --driver sim --source synthetic

Live iPhone feed + SO-101::

    python -m boomber.main --driver so101 --source "rtsp://192.168.1.50:554/live"

Real-hardware modules (capture, detect, so101/policy drivers, visualize) are imported
lazily, so the synthetic + sim path runs with only the core dependencies installed.
"""

from __future__ import annotations

import argparse
import sys

import numpy as np

from boomber.config import load_config
from boomber.depth import DepthEstimator
from boomber.pipeline import TargetingPipeline


def _build_source_detector_depth(cfg, args):
    """Return (source, detector, depth) for the chosen video source."""
    source_str = args.source or cfg.camera.source
    if source_str == "synthetic":
        from boomber.synthetic import default_demo_scene

        scene = default_demo_scene(cfg.camera, fps=cfg.camera.fps, duration_s=args.duration)
        depth = DepthEstimator(cfg.camera, R=scene.detector.R, C=scene.detector.C)
        return scene.source, scene.detector, depth

    # Live path (lazy imports; require opencv + ultralytics).
    cfg.camera.source = source_str
    from boomber.capture import make_source  # noqa: WPS433
    from boomber.detect import YOLODetector  # noqa: WPS433

    source = make_source(cfg.camera)
    detector = YOLODetector(cfg.camera)
    depth = DepthEstimator(cfg.camera)
    return source, detector, depth


def _build_driver(cfg, args):
    if args.driver == "sim":
        from boomber.arm.sim_driver import SimDriver

        return SimDriver(cfg.arm, render=not args.no_viz)
    if args.driver == "so101":
        from boomber.arm.so101_driver import SO101Driver

        return SO101Driver(cfg.arm)
    if args.driver == "policy":
        from boomber.arm.policy_driver import PolicyDriver

        return PolicyDriver(cfg.arm, policy_path=args.policy_path)
    raise ValueError(f"unknown driver: {args.driver}")


def build_pipeline(args) -> TargetingPipeline:
    cfg = load_config(args.config)
    source, detector, depth = _build_source_detector_depth(cfg, args)
    driver = _build_driver(cfg, args)

    on_update = None
    if not args.no_viz and args.driver != "sim":
        try:
            from boomber.visualize import Visualizer

            viz = Visualizer(cfg)
            on_update = viz.update
        except Exception as exc:  # visualize is optional
            print(f"[warn] visualization unavailable: {exc}", file=sys.stderr)

    driver.connect()
    driver.home()
    return TargetingPipeline(
        source=source,
        detector=detector,
        depth=depth,
        driver=driver,
        cfg=cfg,
        on_update=on_update,
        throw_enabled=not args.no_throw,
        predict_mode=args.predict_mode,
    )


def _summarize(history) -> None:
    dets = [r for r in history if r.detection is not None]
    feasible = [r for r in dets if r.solution and r.solution.feasible]
    throws = [r for r in history if r.threw]
    print("\n=== Boomber run summary ===")
    print(f"frames processed : {len(history)}")
    print(f"detections       : {len(dets)}")
    print(f"feasible solutions: {len(feasible)}")
    print(f"throws executed  : {len(throws)}")
    if dets:
        last = dets[-1]
        s = last.solution
        print(
            f"last bearing turn_to = {s.turn_to_deg:+.1f} deg "
            f"(feasible={s.feasible}, reason='{s.reason}')"
        )
        if last.state is not None:
            v = last.state.velocity
            print(f"last target speed = {np.linalg.norm(v):.2f} m/s")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="boomber", description="Vision-guided SO-101 targeting")
    p.add_argument("--config", default=None, help="config dir (default: ./config)")
    p.add_argument("--driver", default="sim", choices=["sim", "so101", "policy"])
    p.add_argument(
        "--source",
        default=None,
        help="'synthetic', an RTSP URL, or a camera index. Overrides camera.yaml.",
    )
    p.add_argument("--duration", type=float, default=1.2, help="synthetic clip length (s)")
    p.add_argument("--predict-mode", default="gravity", choices=["gravity", "measured", "constant_velocity"])
    p.add_argument("--policy-path", default=None, help="checkpoint for --driver policy")
    p.add_argument("--no-throw", action="store_true", help="aim only, never throw")
    p.add_argument("--no-viz", action="store_true", help="disable on-screen rendering")
    p.add_argument("--max-steps", type=int, default=None)
    args = p.parse_args(argv)

    pipeline = build_pipeline(args)
    try:
        history = pipeline.run(max_steps=args.max_steps)
    finally:
        pipeline.driver.disconnect()
    _summarize(history)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
