"""Latency compensation: forward-predict a :class:`TrackState` by the pipeline delay.

By the time a detection has flowed through capture -> detect -> depth -> track, the target
has already moved. :class:`LatencyCompensator` keeps a rolling (EMA) estimate of that
pipeline latency — the gap between when a frame was *captured* and when its state is
*acted on* — and advances a :class:`TrackState` forward by it so the aim/intercept stage
sees where the target *is now*, not where it was.

The forward prediction reuses :func:`boomber.predict.position_at`, so the motion model
matches the rest of the brain. For the ``gravity`` mode velocity is also advanced by
``g * dt`` (constant acceleration), keeping position/velocity self-consistent.

Pure stdlib + numpy; import-safe.
"""

from __future__ import annotations

import time
from contextlib import contextmanager
from typing import Iterator

import numpy as np

from boomber import predict
from boomber.advanced.contracts import TrackState, now
from boomber.synthetic import gravity_vector


class LatencyCompensator:
    """Rolling estimate of pipeline latency + forward state prediction.

    The latency estimate is an exponential moving average (``ema_alpha``) of measured
    capture->act deltas fed via :meth:`observe_latency` (or :meth:`timer`), clamped to
    ``[0, max_latency_s]`` to reject outliers from GC pauses, breakpoints, etc.
    """

    def __init__(
        self,
        latency_s: float = 0.0,
        mode: str = "gravity",
        gravity: float = 9.81,
        ema_alpha: float = 0.3,
        max_latency_s: float = 0.5,
    ) -> None:
        if not 0.0 < ema_alpha <= 1.0:
            raise ValueError(f"ema_alpha must be in (0, 1], got {ema_alpha}")
        if max_latency_s < 0.0:
            raise ValueError(f"max_latency_s must be >= 0, got {max_latency_s}")
        self.mode = mode
        self.gravity = float(gravity)
        self.ema_alpha = float(ema_alpha)
        self.max_latency_s = float(max_latency_s)
        # Seed the EMA with the supplied baseline, clamped into range.
        self._latency_s = float(np.clip(latency_s, 0.0, self.max_latency_s))
        self._initialized = latency_s != 0.0

    # ---- latency estimation -----------------------------------------------------------
    def observe_latency(self, dt_s: float) -> float:
        """EMA-update the latency estimate with one measured delta; return the estimate.

        ``dt_s`` is a measured capture->act delta (seconds). Negative values (clock skew /
        out-of-order) are floored at 0; values are clamped to ``max_latency_s``.
        """
        sample = float(np.clip(dt_s, 0.0, self.max_latency_s))
        if not self._initialized:
            self._latency_s = sample
            self._initialized = True
        else:
            a = self.ema_alpha
            self._latency_s = a * sample + (1.0 - a) * self._latency_s
        return self._latency_s

    @property
    def latency_s(self) -> float:
        """Current latency estimate (seconds), always within ``[0, max_latency_s]``."""
        return self._latency_s

    # ---- compensation -----------------------------------------------------------------
    def compensate(self, state: TrackState, extra_s: float = 0.0) -> TrackState:
        """Return a new :class:`TrackState` advanced by ``latency_s + extra_s``.

        Position comes from :func:`boomber.predict.position_at` (so the motion model is
        shared with the predictor). Velocity is advanced by the mode's acceleration over
        ``dt`` (``+g`` for ``gravity``, measured accel for ``measured``, unchanged for
        ``constant_velocity``); acceleration is preserved; the timestamp advances by ``dt``.
        """
        dt = self._latency_s + float(extra_s)
        if dt <= 0.0:
            # Nothing to compensate: return an independent copy so callers can't alias.
            return TrackState(
                position=np.asarray(state.position, float).copy(),
                velocity=np.asarray(state.velocity, float).copy(),
                acceleration=np.asarray(state.acceleration, float).copy(),
                timestamp=state.timestamp,
                covariance=None if state.covariance is None else state.covariance.copy(),
            )

        t_target = state.timestamp + dt
        new_pos = predict.position_at(state, t_target, mode=self.mode, gravity=self.gravity)

        accel = self._accel(state)
        v0 = np.asarray(state.velocity, float)
        new_vel = v0 + accel * dt

        return TrackState(
            position=np.asarray(new_pos, float),
            velocity=new_vel,
            acceleration=np.asarray(state.acceleration, float).copy(),
            timestamp=t_target,
            covariance=None if state.covariance is None else state.covariance.copy(),
        )

    def _accel(self, state: TrackState) -> np.ndarray:
        """Acceleration used for the velocity advance, matching the predict mode."""
        if self.mode == "gravity":
            return gravity_vector(self.gravity)
        if self.mode == "measured":
            return np.asarray(state.acceleration, float)
        if self.mode == "constant_velocity":
            return np.zeros(3)
        raise ValueError(f"unknown predict mode: {self.mode!r}")

    # ---- timing -----------------------------------------------------------------------
    @contextmanager
    def timer(self) -> Iterator["LatencyCompensator"]:
        """Measure a wall-clock block and feed it to :meth:`observe_latency`.

        Usage::

            with comp.timer():
                ...  # work whose duration approximates the pipeline latency
        """
        start = time.perf_counter()
        try:
            yield self
        finally:
            self.observe_latency(time.perf_counter() - start)

    def observe_capture(self, capture_time: float, act_time: float | None = None) -> float:
        """Convenience: feed a capture->act delta from absolute timestamps.

        ``act_time`` defaults to :func:`boomber.advanced.contracts.now`. Returns the updated
        latency estimate.
        """
        at = now() if act_time is None else act_time
        return self.observe_latency(at - capture_time)
