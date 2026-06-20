"""The real-time targeting loop wiring every stage together.

``capture -> detect -> depth -> track -> predict -> intercept -> arm``. The pipeline is
agnostic to *which* :class:`FrameSource`, :class:`Detector`, and
:class:`~boomber.arm.driver.ArmDriver` it's given, so the same code runs the synthetic demo
and the live iPhone + SO-101 rig.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np

from boomber.arm.driver import ArmDriver
from boomber.config import AppConfig
from boomber.depth import DepthEstimator
from boomber.interfaces import Detector, FrameSource
from boomber.intercept import solve_intercept
from boomber.predict import predict_trajectory
from boomber.track import TargetTracker
from boomber.types import (
    Detection,
    InterceptSolution,
    Observation3D,
    TrackState,
    Trajectory,
)


@dataclass
class PipelineResult:
    """Everything produced for one frame — handed to the on_update hook / collected."""

    timestamp: float
    frame: Optional[np.ndarray]
    detection: Optional[Detection]
    observation: Optional[Observation3D]
    state: Optional[TrackState]
    trajectory: Optional[Trajectory]
    solution: Optional[InterceptSolution]
    threw: bool = False


class TargetingPipeline:
    def __init__(
        self,
        source: FrameSource,
        detector: Detector,
        depth: DepthEstimator,
        driver: ArmDriver,
        cfg: AppConfig,
        tracker: TargetTracker | None = None,
        on_update: Callable[[PipelineResult], None] | None = None,
        throw_enabled: bool = True,
        predict_mode: str = "gravity",
        predict_horizon_s: float | None = None,
        launch_point: np.ndarray | None = None,
    ):
        self.source = source
        self.detector = detector
        self.depth = depth
        self.driver = driver
        self.cfg = cfg
        self.tracker = tracker or TargetTracker()
        self.on_update = on_update
        self.throw_enabled = throw_enabled
        self.predict_mode = predict_mode
        self.predict_horizon_s = predict_horizon_s or cfg.intercept.t_max
        self.launch_point = (
            np.zeros(3) if launch_point is None else np.asarray(launch_point, float)
        )
        self._has_thrown = False

    def step(self) -> PipelineResult:
        """Process exactly one frame. Propagates StopIteration when the source ends."""
        ts, frame = self.source.read()
        det = self.detector.detect(frame, ts)

        if det is None:
            result = PipelineResult(ts, frame, None, None, None, None, None)
            self._emit(result)
            return result

        obs = self.depth.locate(det)
        state = self.tracker.update(obs)
        traj = predict_trajectory(
            state,
            horizon_s=self.predict_horizon_s,
            dt=self.cfg.intercept.t_step,
            mode=self.predict_mode,
            gravity=self.cfg.intercept.gravity,
        )
        solution = solve_intercept(
            state,
            self.cfg.intercept,
            launch_point=self.launch_point,
            predict_mode=self.predict_mode,
        )

        # Always aim (Tier T1): track the bearing even when no throw is feasible.
        self.driver.aim(solution.turn_to_deg)

        threw = False
        if self.throw_enabled and solution.feasible and not self._has_thrown:
            self.driver.throw(solution)
            self._has_thrown = True
            threw = True

        result = PipelineResult(ts, frame, det, obs, state, traj, solution, threw)
        self._emit(result)
        return result

    def run(self, max_steps: int | None = None) -> list[PipelineResult]:
        """Run until the source is exhausted (or ``max_steps``). Returns the history."""
        history: list[PipelineResult] = []
        steps = 0
        while max_steps is None or steps < max_steps:
            try:
                history.append(self.step())
            except StopIteration:
                break
            steps += 1
        return history

    def rearm(self) -> None:
        """Allow another throw (e.g. after reloading a ball)."""
        self._has_thrown = False

    def _emit(self, result: PipelineResult) -> None:
        if self.on_update is not None:
            self.on_update(result)
