"""Robust tracking front-end: outlier rejection, reacquisition and confidence gating.

A bare :class:`~boomber.track.TargetTracker` (the core 9-state constant-acceleration Kalman
filter) trusts every measurement it is handed. In the field, detections include spurious
boxes (background, reflections, the wrong object) and momentary dropouts. This module adds a
thin robustness layer the pipeline can use *before* the KF correction:

* **Innovation gating** — accept a measurement only if its Mahalanobis distance from the
  filter's prediction is within a chi-squared gate (3 DOF, position-only). This uses the
  KF's own covariance, so the gate self-tunes: it is wide while the track is uncertain
  (just initialised / coasting) and tight once the estimate has settled.
* **Confidence / size gating** — drop detections below a confidence floor or with a
  degenerate bounding box before they ever reach depth/tracking.
* **Reacquisition policy** — on a miss (no/rejected measurement) the filter *coasts*
  (predict-only) for up to ``max_coast_s``; after ``reacquire_after`` consecutive rejects
  the track is reset so the next plausible detection re-seeds it.

Pure numpy + scipy (``scipy.stats.chi2`` for the gate threshold); both are installed, so the
module is import-safe with no heavy/optional dependencies. The free functions
(:func:`mahalanobis_distance`, :func:`gate`, :func:`confidence_gate`) are directly usable by
the pipeline; :class:`RobustTracker` wraps a :class:`~boomber.track.TargetTracker` and
applies the whole policy.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
from scipy.stats import chi2

from boomber.advanced.contracts import Detection, Observation3D, TrackState
from boomber.predict import position_at
from boomber.track import TargetTracker

__all__ = [
    "mahalanobis_distance",
    "gate",
    "confidence_gate",
    "RobustTracker",
]


def _position_innovation_cov(state: TrackState, meas_var: float) -> Optional[np.ndarray]:
    """Innovation covariance ``S`` for a position-only measurement, or ``None``.

    The core KF measures position only (``H`` picks the first three state components), so
    ``S = H P H^T + R = P[0:3, 0:3] + meas_var * I``. Returns ``None`` when the state has no
    covariance (an uninitialised filter cannot supply a gate).
    """
    if state.covariance is None:
        return None
    P = np.asarray(state.covariance, float)
    if P.shape[0] < 3 or P.shape[1] < 3:
        return None
    pos_block = P[0:3, 0:3]
    return pos_block + float(meas_var) * np.eye(3)


def mahalanobis_distance(
    obs: Observation3D, state: TrackState, meas_var: float = 1e-3
) -> float:
    """Mahalanobis distance of ``obs`` from the predicted ``state`` position.

    Computes ``sqrt((z - Hx)^T S^-1 (z - Hx))`` where ``z`` is the observed position, ``Hx``
    is the state position and ``S`` is the position-block innovation covariance
    (``P[0:3,0:3] + meas_var I``). Returns ``inf`` when ``state`` carries no covariance (no
    gate can be formed) or ``S`` is singular.
    """
    S = _position_innovation_cov(state, meas_var)
    if S is None:
        return float("inf")
    z = np.asarray(obs.position, float)
    hx = np.asarray(state.position, float)
    y = z - hx  # innovation
    try:
        sol = np.linalg.solve(S, y)
    except np.linalg.LinAlgError:
        return float("inf")
    d2 = float(y @ sol)
    if d2 < 0.0:  # numerical guard against a non-PD S
        return float("inf")
    return float(np.sqrt(d2))


def gate(
    obs: Observation3D,
    state: TrackState,
    prob: float = 0.99,
    meas_var: float = 1e-3,
) -> bool:
    """True if ``obs`` falls within the chi-squared innovation gate of ``state``.

    The squared Mahalanobis distance of a valid measurement is chi-squared distributed with
    3 degrees of freedom (position-only); ``prob`` is the gate's containment probability
    (e.g. ``0.99`` accepts 99% of true measurements). An uninitialised state (no covariance)
    cannot be gated, so the measurement is accepted (``True``) to allow track seeding.
    """
    S = _position_innovation_cov(state, meas_var)
    if S is None:
        # No covariance yet (filter not initialised): accept so the track can seed.
        return True
    threshold = float(chi2.ppf(prob, df=3))
    d = mahalanobis_distance(obs, state, meas_var)
    if not np.isfinite(d):
        return False
    return d * d <= threshold


def confidence_gate(det: Optional[Detection], min_confidence: float) -> bool:
    """True if ``det`` is a usable detection above the confidence / size floor.

    Rejects ``None``, detections below ``min_confidence`` and degenerate boxes (non-positive
    width/height, i.e. a zero-area / invalid bounding box). NaN confidence is rejected.
    """
    if det is None:
        return False
    conf = det.confidence
    if conf != conf or conf < float(min_confidence):  # NaN or below floor
        return False
    if det.width <= 0.0 or det.height <= 0.0:
        return False
    return True


class RobustTracker:
    """A robustness wrapper around the core :class:`~boomber.track.TargetTracker`.

    Applies confidence + innovation gating to each incoming :class:`Observation3D`, coasts
    (predict-only) through short dropouts, and reacquires (resets) after a run of rejected
    measurements so a stale filter cannot lock onto an outlier. Exposes the same smoothed
    :class:`TrackState` the core filter produces.
    """

    def __init__(
        self,
        tracker: Optional[TargetTracker] = None,
        gate_prob: float = 0.99,
        min_confidence: float = 0.3,
        reacquire_after: int = 5,
        max_coast_s: float = 0.4,
        meas_var: float = 1e-3,
    ) -> None:
        self.tracker = tracker if tracker is not None else TargetTracker()
        self.gate_prob = float(gate_prob)
        self.min_confidence = float(min_confidence)
        self.reacquire_after = int(reacquire_after)
        self.max_coast_s = float(max_coast_s)
        self.meas_var = float(meas_var)

        # Last good smoothed state (kept so we can return a coasted estimate on misses).
        self._state: Optional[TrackState] = None
        # Consecutive rejected/missed measurements since the last accepted one.
        self._reject_streak = 0
        # Timestamp of the last accepted measurement (for coast-window bookkeeping).
        self._last_good_t: Optional[float] = None
        # Whether the most recent update returned a coasted (predict-only) estimate.
        self._coasting = False

    # ------------------------------------------------------------------ accessors
    @property
    def initialized(self) -> bool:
        """True once the underlying filter holds a state estimate."""
        return self.tracker.initialized

    @property
    def coasting(self) -> bool:
        """True if the last :meth:`update` produced a predict-only (coasted) estimate."""
        return self._coasting

    @property
    def state(self) -> Optional[TrackState]:
        """The most recent smoothed (or coasted) state, or ``None`` before init."""
        return self._state

    # ------------------------------------------------------------------ lifecycle
    def reset(self) -> None:
        """Drop the filter state and all robustness bookkeeping."""
        self.tracker.reset()
        self._state = None
        self._reject_streak = 0
        self._last_good_t = None
        self._coasting = False

    # ------------------------------------------------------------------ core update
    def update(self, obs: Optional[Observation3D]) -> Optional[TrackState]:
        """Filter one (possibly absent / outlier) observation through the robustness policy.

        Acceptance path: a non-``None`` observation passing the confidence floor *and* the
        innovation gate is fed to the KF; the streak resets and the smoothed state is
        returned. Rejection / miss path: the streak grows; while the track is initialised
        and inside the coast window the state is forward-predicted (coasted) and returned;
        once the streak reaches ``reacquire_after`` the filter is reset to reacquire.

        Returns the current state estimate (smoothed or coasted), or ``None`` when the track
        is not (yet) established.
        """
        accepted = False
        if obs is not None and self._observation_ok(obs):
            self._accept(obs)
            accepted = True

        if accepted:
            return self._state

        # --- reject / miss path ---
        self._reject_streak += 1
        self._coasting = False

        # Too many consecutive rejects: drop the (likely diverged) track and reacquire.
        if self._reject_streak >= self.reacquire_after:
            self.reset()
            return None

        # Coast (predict-only) within the allowed window so a brief dropout / lone outlier
        # does not kill the estimate.
        if self._state is not None and self._last_good_t is not None:
            t_now = self._reference_time(obs)
            if t_now - self._last_good_t <= self.max_coast_s:
                self._state = self._coast_to(t_now)
                self._coasting = True
                return self._state

        return self._state

    # ------------------------------------------------------------------ internals
    def _observation_ok(self, obs: Observation3D) -> bool:
        """Confidence floor + innovation gate against the current state."""
        if obs.confidence != obs.confidence or obs.confidence < self.min_confidence:
            return False  # NaN or low-confidence observation
        if self._state is None or not self.initialized:
            return True  # nothing to gate against yet: let it seed
        return gate(obs, self._state, prob=self.gate_prob, meas_var=self.meas_var)

    def _accept(self, obs: Observation3D) -> None:
        self._state = self.tracker.update(obs)
        self._reject_streak = 0
        self._last_good_t = obs.timestamp
        self._coasting = False

    def _coast_to(self, t: float) -> TrackState:
        """Forward-predict the last good state to time ``t`` (ballistic gravity model)."""
        assert self._state is not None
        prev = self._state
        new_pos = position_at(prev, t, mode="gravity")
        dt = t - prev.timestamp
        from boomber.synthetic import gravity_vector

        new_vel = np.asarray(prev.velocity, float) + gravity_vector(9.81) * dt
        return TrackState(
            position=np.asarray(new_pos, float),
            velocity=new_vel,
            acceleration=np.asarray(prev.acceleration, float),
            timestamp=t,
            covariance=(None if prev.covariance is None else np.asarray(prev.covariance, float).copy()),
        )

    def _reference_time(self, obs: Optional[Observation3D]) -> float:
        """Time reference for the coast window: the observation's stamp if present."""
        if obs is not None:
            return float(obs.timestamp)
        # No observation timestamp on a true miss: assume one nominal step past last good.
        assert self._last_good_t is not None
        return self._last_good_t
