"""Hardware-free evaluation harness for the Boomber targeting brain.

Builds deterministic synthetic scenarios (a known :class:`SyntheticBallisticTarget` viewed
through a calibrated :class:`CameraConfig`), runs them through the *real* core pipeline with
a headless :class:`~boomber.arm.sim_driver.SimDriver`, and scores each run into an
:class:`~boomber.advanced.contracts.EvalMetrics`. Aggregating a suite yields an
:class:`~boomber.advanced.contracts.EvalReport` plus a printable scorecard.

Everything here is pure numpy + stdlib + the core ``boomber`` package — no optional/heavy
deps — and fully deterministic given a seed, so it doubles as a regression test for the
whole brain (depth -> track -> predict -> intercept -> aim).

Metrics computed per scenario (see :class:`EvalMetrics`):

* ``feasible`` / ``threw`` / ``hit`` — verdict flags.
* ``aim_error_deg`` — **minimum** commanded-bearing error vs. the ground-truth target
  bearing over the run (best alignment the arm achieved).
* ``intercept_error_m`` — distance between the solved intercept point and the true target
  position at the solved intercept time (NaN if never feasible).
* ``track_rmse_m`` — RMS of estimated-vs-true position over detected frames.
* ``detection_rate`` — fraction of frames that produced a detection.
* ``latency_ms`` — mean wall-clock compute time per pipeline step.
* ``extra`` — ``time_to_first_feasible_s`` and the headline counts.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np

from boomber import geometry
from boomber.arm.sim_driver import SimDriver
from boomber.config import AppConfig, CameraConfig
from boomber.depth import DepthEstimator
from boomber.pipeline import PipelineResult, TargetingPipeline
from boomber.synthetic import SyntheticBallisticTarget, SyntheticDetector, SyntheticFrameSource

from boomber.advanced.contracts import EvalMetrics, EvalReport

__all__ = [
    "Scenario",
    "ScenarioGenerator",
    "run_scenario",
    "evaluate",
    "print_report",
]


# --------------------------------------------------------------------------------------
# Scenario definition
# --------------------------------------------------------------------------------------
@dataclass
class Scenario:
    """A self-contained, reproducible evaluation case.

    ``target`` is the ground-truth ballistic trajectory; ``camera`` provides the
    intrinsics/extrinsics it is projected through. The optional ``cam_eye`` / ``cam_target``
    fix the camera pose used to build the extrinsic (so the camera looks at the scene); when
    omitted the camera's own configured extrinsic (:func:`geometry.build_extrinsic`) is used.
    """

    name: str
    target: SyntheticBallisticTarget
    camera: CameraConfig
    fps: float = 30.0
    duration_s: float = 1.2
    seed: int = 0
    hit_radius_m: float = 0.08
    pixel_noise_std: float = 1.0
    miss_prob: float = 0.0
    cam_eye: Optional[np.ndarray] = None
    cam_target: Optional[np.ndarray] = None

    def extrinsic(self) -> tuple[np.ndarray, np.ndarray]:
        """Return the ``(R, C)`` arm->camera extrinsic used to project this scenario."""
        if self.cam_eye is not None and self.cam_target is not None:
            eye = np.asarray(self.cam_eye, float)
            R = geometry.look_at_rotation(eye, np.asarray(self.cam_target, float))
            return R, eye
        return geometry.build_extrinsic(self.camera)


# --------------------------------------------------------------------------------------
# Scenario generation
# --------------------------------------------------------------------------------------
class ScenarioGenerator:
    """Deterministic factory for evaluation scenarios.

    Seeded so a given ``seed`` always yields the same suite — essential for the harness to
    behave as a stable regression test.
    """

    def __init__(self, seed: int = 0) -> None:
        self.seed = int(seed)
        self._rng = np.random.default_rng(self.seed)

    # -- helpers ---------------------------------------------------------------
    @staticmethod
    def _camera(cfg: AppConfig | None) -> CameraConfig:
        return (cfg.camera if cfg is not None else CameraConfig())

    #: Proven side/above camera pose (matches :func:`synthetic.default_demo_scene`): looks
    #: at the arm's reachable zone so a lobbed ball stays well framed for its visible flight.
    DEFAULT_EYE = np.array([0.1, 0.7, 0.45])
    DEFAULT_CENTER = np.array([0.35, 0.0, 0.25])

    def _make(
        self,
        name: str,
        p0: np.ndarray,
        v0: np.ndarray,
        camera: CameraConfig,
        *,
        g: float = 9.81,
        duration_s: float = 1.2,
        fps: float = 30.0,
        seed: int | None = None,
        eye: np.ndarray | None = None,
        center: np.ndarray | None = None,
    ) -> Scenario:
        """Build a :class:`Scenario` with a side-mounted camera looking at the path."""
        if eye is None:
            eye = self.DEFAULT_EYE
        if center is None:
            center = self.DEFAULT_CENTER
        return Scenario(
            name=name,
            target=SyntheticBallisticTarget(
                p0=np.asarray(p0, float), v0=np.asarray(v0, float), g=g, t0=0.0
            ),
            camera=camera,
            fps=fps,
            duration_s=duration_s,
            seed=self.seed if seed is None else int(seed),
            cam_eye=np.asarray(eye, float),
            cam_target=np.asarray(center, float),
        )

    # -- public API ------------------------------------------------------------
    def standard_suite(self, cfg: AppConfig | None = None) -> list[Scenario]:
        """A curated, fixed set of representative cases.

        Covers a feasible lob, a fast direct throw, a crossing target (lead required), a
        rising/falling arc, and a far target that should be infeasible-but-still-aimed.
        """
        cam = self._camera(cfg)
        g = cfg.intercept.gravity if cfg is not None else 9.81

        scenarios = [
            # Gentle lob arcing through the reachable zone (the canonical demo case).
            self._make(
                "lob",
                p0=[0.22, -0.28, 0.12],
                v0=[0.05, 0.50, 1.70],
                camera=cam,
                g=g,
            ),
            # Fast, low, near-frontal approach — short feasible window.
            self._make(
                "fast_frontal",
                p0=[0.40, -0.10, 0.30],
                v0=[-0.20, 0.25, 0.90],
                camera=cam,
                g=g,
                duration_s=0.8,
            ),
            # Crossing left-to-right in front of the arm: requires leading the target.
            self._make(
                "crossing",
                p0=[0.30, -0.30, 0.20],
                v0=[0.0, 0.60, 1.30],
                camera=cam,
                g=g,
                duration_s=0.9,
            ),
            # High rising arc that climbs through the reachable zone.
            self._make(
                "high_arc",
                p0=[0.25, -0.20, 0.10],
                v0=[0.05, 0.35, 2.00],
                camera=cam,
                g=g,
            ),
            # Far target: outside the arm's horizontal reach -> infeasible, still aims.
            self._make(
                "far_infeasible",
                p0=[1.20, -0.20, 0.30],
                v0=[0.10, 0.30, 1.20],
                camera=cam,
                g=g,
                eye=np.array([0.6, 1.4, 0.7]),
                center=np.array([1.2, 0.0, 0.3]),
            ),
        ]
        return scenarios

    def random(self, n: int, cfg: AppConfig | None = None) -> list[Scenario]:
        """``n`` randomized-but-reproducible scenarios drawn from the generator's RNG."""
        cam = self._camera(cfg)
        g = cfg.intercept.gravity if cfg is not None else 9.81
        out: list[Scenario] = []
        for i in range(int(n)):
            r = self._rng
            # Start in front of the arm, low and right; lob upward + crossing toward +y so
            # the ball sweeps through the framed reachable zone (see DEFAULT_EYE/CENTER).
            p0 = np.array(
                [
                    r.uniform(0.22, 0.38),       # x forward, within plausible reach
                    r.uniform(-0.30, -0.10),     # y starts on the right
                    r.uniform(0.10, 0.22),       # z low
                ]
            )
            v0 = np.array(
                [
                    r.uniform(-0.10, 0.12),
                    r.uniform(0.40, 0.65),       # crossing toward +y
                    r.uniform(1.30, 2.00),       # upward lob
                ]
            )
            out.append(
                self._make(
                    f"rand_{i:02d}",
                    p0=p0,
                    v0=v0,
                    camera=cam,
                    g=g,
                    duration_s=0.9,
                    seed=self.seed + 1 + i,
                )
            )
        return out


# --------------------------------------------------------------------------------------
# Running + scoring
# --------------------------------------------------------------------------------------
def _build_default_pipeline(
    scenario: Scenario, cfg: AppConfig
) -> tuple[TargetingPipeline, SimDriver]:
    """Wire a headless pipeline (synthetic source/detector + SimDriver) for ``scenario``."""
    R, C = scenario.extrinsic()
    source = SyntheticFrameSource(
        fps=scenario.fps, duration_s=scenario.duration_s, start_time=0.0
    )
    detector = SyntheticDetector(
        scenario.target,
        scenario.camera,
        R=R,
        C=C,
        pixel_noise_std=scenario.pixel_noise_std,
        seed=scenario.seed,
        miss_prob=scenario.miss_prob,
    )
    depth = DepthEstimator(scenario.camera, R=R, C=C)
    driver = SimDriver(cfg.arm, render=False)
    driver.connect()
    driver.home()
    pipe = TargetingPipeline(
        source=source,
        detector=detector,
        depth=depth,
        driver=driver,
        cfg=cfg,
        throw_enabled=True,
        predict_mode="gravity",
    )
    return pipe, driver


def run_scenario(
    scenario: Scenario,
    cfg: AppConfig,
    build_pipeline: Callable[[Scenario, AppConfig], tuple[TargetingPipeline, SimDriver]] | None = None,
) -> EvalMetrics:
    """Run one scenario through the pipeline and score it into :class:`EvalMetrics`.

    ``build_pipeline`` lets callers inject an alternate wiring (e.g. the advanced pipeline);
    it must return ``(pipeline, driver)`` where ``pipeline`` exposes a ``step()`` raising
    :class:`StopIteration` at the end (the core :class:`TargetingPipeline` contract) and
    ``driver`` is the :class:`SimDriver` so throw/aim history can be inspected.
    """
    builder = build_pipeline or _build_default_pipeline
    pipe, driver = builder(scenario, cfg)

    results: list[PipelineResult] = []
    latencies_ms: list[float] = []
    while True:
        t0 = time.perf_counter()
        try:
            res = pipe.step()
        except StopIteration:
            break
        latencies_ms.append((time.perf_counter() - t0) * 1e3)
        results.append(res)

    return _score(scenario, cfg, results, driver, latencies_ms)


def _score(
    scenario: Scenario,
    cfg: AppConfig,
    results: list[PipelineResult],
    driver: SimDriver,
    latencies_ms: list[float],
) -> EvalMetrics:
    """Compute :class:`EvalMetrics` from a finished run."""
    n_frames = len(results)
    detected = [r for r in results if r.detection is not None]
    n_det = len(detected)

    detection_rate = (n_det / n_frames) if n_frames else 0.0
    latency_ms = float(np.mean(latencies_ms)) if latencies_ms else float("nan")

    # --- track RMSE vs. ground truth over detected frames ---------------------
    sq_errs: list[float] = []
    for r in detected:
        if r.state is None:
            continue
        truth = scenario.target.position_at(r.state.timestamp)
        sq_errs.append(float(np.sum((np.asarray(r.state.position, float) - truth) ** 2)))
    track_rmse_m = float(np.sqrt(np.mean(sq_errs))) if sq_errs else float("nan")

    # --- aim error: min |commanded bearing - true bearing| over detected frames ---
    aim_errs: list[float] = []
    for r in detected:
        if r.solution is None:
            continue
        true_bearing = geometry.bearing_deg(scenario.target.position_at(r.timestamp))
        aim_errs.append(abs(_wrap_deg(r.solution.turn_to_deg - true_bearing)))
    aim_error_deg = float(np.min(aim_errs)) if aim_errs else float("nan")

    # --- feasibility + time-to-first-feasible --------------------------------
    feasible = False
    time_to_first_feasible_s = float("nan")
    first_feasible: Optional[PipelineResult] = None
    t_start = results[0].timestamp if results else 0.0
    for r in results:
        if r.solution is not None and r.solution.feasible:
            feasible = True
            first_feasible = r
            time_to_first_feasible_s = float(r.timestamp - t_start)
            break

    # --- intercept error vs. ground truth at the solved intercept time -------
    intercept_error_m = float("nan")
    if first_feasible is not None and first_feasible.solution is not None:
        sol = first_feasible.solution
        if sol.intercept_point is not None and sol.intercept_time is not None:
            truth = scenario.target.position_at(sol.intercept_time)
            intercept_error_m = float(
                np.linalg.norm(np.asarray(sol.intercept_point, float) - truth)
            )

    # --- throw / hit verdict --------------------------------------------------
    threw = len(driver.throws) > 0
    hit = bool(
        feasible
        and (intercept_error_m == intercept_error_m)  # not NaN
        and intercept_error_m <= scenario.hit_radius_m
    )

    return EvalMetrics(
        scenario=scenario.name,
        hit=hit,
        feasible=feasible,
        threw=threw,
        intercept_error_m=intercept_error_m,
        aim_error_deg=aim_error_deg,
        track_rmse_m=track_rmse_m,
        detection_rate=detection_rate,
        latency_ms=latency_ms,
        n_frames=n_frames,
        extra={
            "n_detections": n_det,
            "n_throws": len(driver.throws),
            "time_to_first_feasible_s": time_to_first_feasible_s,
            "hit_radius_m": scenario.hit_radius_m,
        },
    )


def _wrap_deg(a: float) -> float:
    """Wrap an angle (degrees) to ``[-180, 180]`` so bearing diffs are signed-shortest."""
    return float((a + 180.0) % 360.0 - 180.0)


def evaluate(
    scenarios: list[Scenario],
    cfg: AppConfig,
    config_name: str = "",
    build_pipeline: Callable[[Scenario, AppConfig], tuple[TargetingPipeline, SimDriver]] | None = None,
) -> EvalReport:
    """Run every scenario and bundle the per-scenario metrics into an :class:`EvalReport`."""
    metrics = [run_scenario(s, cfg, build_pipeline=build_pipeline) for s in scenarios]
    return EvalReport(metrics=metrics, config_name=config_name)


# --------------------------------------------------------------------------------------
# Reporting
# --------------------------------------------------------------------------------------
def print_report(report: EvalReport, printer: Callable[[str], None] | None = None) -> str:
    """Render a human-readable scorecard for ``report`` and print it.

    Returns the rendered string (so it can also be logged/asserted on); ``printer`` defaults
    to :func:`print` and can be swapped in tests to capture output silently.
    """
    out = printer or print
    lines: list[str] = []

    title = "Boomber evaluation"
    if report.config_name:
        title += f"  [{report.config_name}]"
    lines.append(title)
    lines.append("=" * max(len(title), 72))

    header = (
        f"{'scenario':<16}{'feas':>5}{'threw':>6}{'hit':>4}"
        f"{'aim°':>8}{'icpt_m':>9}{'rmse_m':>9}{'det%':>7}{'ms':>7}"
    )
    lines.append(header)
    lines.append("-" * len(header))

    for m in report.metrics:
        lines.append(
            f"{m.scenario:<16}"
            f"{_yn(m.feasible):>5}"
            f"{_yn(m.threw):>6}"
            f"{_yn(m.hit):>4}"
            f"{_num(m.aim_error_deg, 2):>8}"
            f"{_num(m.intercept_error_m, 3):>9}"
            f"{_num(m.track_rmse_m, 3):>9}"
            f"{_num(100.0 * m.detection_rate, 0):>7}"
            f"{_num(m.latency_ms, 1):>7}"
        )

    lines.append("-" * len(header))
    s = report.summary()
    lines.append(
        f"n={s['n']}  hit_rate={s['hit_rate']:.2f}  feasible_rate={s['feasible_rate']:.2f}"
    )
    lines.append(
        f"mean aim={_num(s['mean_aim_error_deg'], 2)}°  "
        f"intercept={_num(s['mean_intercept_error_m'], 3)}m  "
        f"rmse={_num(s['mean_track_rmse_m'], 3)}m  "
        f"det={_num(100.0 * s['mean_detection_rate'], 0)}%  "
        f"latency={_num(s['mean_latency_ms'], 1)}ms"
    )

    text = "\n".join(lines)
    out(text)
    return text


def _yn(b: bool) -> str:
    return "Y" if b else "-"


def _num(x: float, ndigits: int) -> str:
    if x != x:  # NaN
        return "--"
    return f"{x:.{ndigits}f}"
