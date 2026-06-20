"""Tests for boomber.advanced.robust (innovation gating, reacquisition, confidence gating).

Deterministic, hardware-free, seeded. Uses only installed deps (numpy + scipy via the module
under test). Core property: an outlier far from the filter's prediction is rejected while an
inlier is accepted, plus confidence/size gating and the coast/reacquire lifecycle.
"""

from __future__ import annotations

import importlib

import numpy as np

from boomber.advanced.robust import (
    RobustTracker,
    confidence_gate,
    gate,
    mahalanobis_distance,
)
from boomber.synthetic import SyntheticBallisticTarget
from boomber.track import TargetTracker
from boomber.types import Detection, Observation3D


def _obs(p, t: float, conf: float = 0.95) -> Observation3D:
    return Observation3D(position=np.asarray(p, float), timestamp=float(t), confidence=conf)


def _det(conf: float = 0.95, width: float = 20.0, height: float = 20.0) -> Detection:
    return Detection(
        u=320.0, v=240.0, width=width, height=height, confidence=conf, timestamp=0.0
    )


def _confirmed_state(p0, v0, n: int = 8, dt: float = 1.0 / 30.0) -> tuple[TargetTracker, object]:
    """Run a clean ballistic track through the core KF so it has a tight covariance."""
    tracker = TargetTracker()
    target = SyntheticBallisticTarget(p0=np.asarray(p0, float), v0=np.asarray(v0, float))
    state = None
    for i in range(n):
        t = i * dt
        state = tracker.update(_obs(target.position_at(t), t))
    return tracker, state


# --------------------------------------------------------------------------- import safety
def test_import_is_side_effect_free() -> None:
    # Importing must not require any heavy/optional dep (only numpy + scipy).
    importlib.import_module("boomber.advanced.robust")


# --------------------------------------------------------------------------- mahalanobis
def test_mahalanobis_zero_at_prediction() -> None:
    _, state = _confirmed_state([0.3, 0.0, 0.5], [0.0, 0.2, 1.0])
    # Observation exactly at the predicted position -> distance ~ 0.
    d = mahalanobis_distance(_obs(state.position, state.timestamp), state)
    assert d >= 0.0
    assert d < 1e-3


def test_mahalanobis_grows_with_offset() -> None:
    _, state = _confirmed_state([0.3, 0.0, 0.5], [0.0, 0.2, 1.0])
    near = mahalanobis_distance(_obs(state.position + 0.01, state.timestamp), state)
    far = mahalanobis_distance(_obs(state.position + 1.0, state.timestamp), state)
    assert far > near


def test_mahalanobis_inf_without_covariance() -> None:
    # A state with no covariance cannot supply a gate.
    from boomber.types import TrackState

    s = TrackState(
        position=np.zeros(3), velocity=np.zeros(3), acceleration=np.zeros(3),
        timestamp=0.0, covariance=None,
    )
    assert mahalanobis_distance(_obs([1.0, 1.0, 1.0], 0.0), s) == float("inf")


# --------------------------------------------------------------------------- gate (core req)
def test_inlier_accepted_outlier_rejected() -> None:
    _, state = _confirmed_state([0.3, 0.0, 0.5], [0.0, 0.2, 1.0])

    # Inlier: a few mm from the prediction -> inside the 99% gate.
    inlier = _obs(state.position + np.array([0.005, -0.003, 0.004]), state.timestamp)
    assert gate(inlier, state, prob=0.99) is True

    # Outlier: 1 m away from the prediction -> well outside the gate.
    outlier = _obs(state.position + np.array([1.0, 0.0, 0.0]), state.timestamp)
    assert gate(outlier, state, prob=0.99) is False


def test_gate_accepts_when_uninitialised() -> None:
    # Without covariance, the gate must allow seeding (return True).
    from boomber.types import TrackState

    s = TrackState(
        position=np.zeros(3), velocity=np.zeros(3), acceleration=np.zeros(3),
        timestamp=0.0, covariance=None,
    )
    assert gate(_obs([5.0, 5.0, 5.0], 0.0), s) is True


# --------------------------------------------------------------------------- confidence_gate
def test_confidence_gate() -> None:
    assert confidence_gate(_det(conf=0.9), 0.3) is True
    assert confidence_gate(_det(conf=0.1), 0.3) is False
    assert confidence_gate(None, 0.3) is False
    # Degenerate box (zero area) rejected even with high confidence.
    assert confidence_gate(_det(conf=0.99, width=0.0), 0.3) is False
    assert confidence_gate(_det(conf=0.99, height=-5.0), 0.3) is False
    # NaN confidence rejected.
    assert confidence_gate(_det(conf=float("nan")), 0.3) is False


# --------------------------------------------------------------------------- RobustTracker
def test_robusttracker_accepts_clean_track() -> None:
    rt = RobustTracker(min_confidence=0.3)
    target = SyntheticBallisticTarget(p0=np.array([0.3, 0.0, 0.5]), v0=np.array([0.0, 0.2, 1.0]))
    dt = 1.0 / 30.0
    state = None
    for i in range(10):
        t = i * dt
        state = rt.update(_obs(target.position_at(t), t))
    assert rt.initialized
    assert state is not None
    assert not rt.coasting
    # Tracks the ground truth closely.
    err = np.linalg.norm(state.position - target.position_at(9 * dt))
    assert err < 0.05


def test_robusttracker_rejects_outlier_keeps_estimate() -> None:
    rt = RobustTracker(min_confidence=0.3, gate_prob=0.99, reacquire_after=5, max_coast_s=1.0)
    target = SyntheticBallisticTarget(p0=np.array([0.3, 0.0, 0.5]), v0=np.array([0.0, 0.2, 1.0]))
    dt = 1.0 / 30.0
    # Establish a clean track.
    for i in range(8):
        t = i * dt
        rt.update(_obs(target.position_at(t), t))
    good = rt.state
    assert good is not None

    # Feed one wild outlier 2 m away: it must be rejected (track coasts, not jumps to it).
    t_bad = 8 * dt
    rt.update(_obs(target.position_at(t_bad) + np.array([2.0, 0.0, 0.0]), t_bad))
    assert rt.coasting  # rejected -> coasted, not corrected
    # The coasted estimate stays near the true trajectory, far from the outlier.
    assert np.linalg.norm(rt.state.position - target.position_at(t_bad)) < 0.1
    assert np.linalg.norm(rt.state.position - (target.position_at(t_bad) + np.array([2.0, 0.0, 0.0]))) > 1.5


def test_robusttracker_low_confidence_rejected() -> None:
    rt = RobustTracker(min_confidence=0.5)
    target = SyntheticBallisticTarget(p0=np.array([0.3, 0.0, 0.5]), v0=np.array([0.0, 0.2, 1.0]))
    dt = 1.0 / 30.0
    for i in range(6):
        t = i * dt
        rt.update(_obs(target.position_at(t), t, conf=0.9))
    last_good_t = rt._last_good_t
    # A low-confidence observation must not advance the accepted-measurement time.
    t = 6 * dt
    rt.update(_obs(target.position_at(t), t, conf=0.1))
    assert rt._last_good_t == last_good_t  # not accepted


def test_robusttracker_reacquires_after_streak() -> None:
    rt = RobustTracker(min_confidence=0.3, reacquire_after=3, max_coast_s=10.0)
    target = SyntheticBallisticTarget(p0=np.array([0.3, 0.0, 0.5]), v0=np.array([0.0, 0.2, 1.0]))
    dt = 1.0 / 30.0
    for i in range(6):
        t = i * dt
        rt.update(_obs(target.position_at(t), t))
    assert rt.initialized

    # Three consecutive rejected (outlier) measurements -> reacquire (reset).
    base = 6 * dt
    out = None
    for i in range(3):
        t = base + i * dt
        out = rt.update(_obs(target.position_at(t) + np.array([3.0, 0.0, 0.0]), t))
    assert out is None
    assert not rt.initialized

    # Next plausible detection re-seeds the track.
    t = base + 3 * dt
    state = rt.update(_obs(target.position_at(t), t))
    assert state is not None
    assert rt.initialized


def test_robusttracker_miss_then_reacquire_on_none() -> None:
    rt = RobustTracker(min_confidence=0.3, reacquire_after=2, max_coast_s=0.001)
    target = SyntheticBallisticTarget(p0=np.array([0.3, 0.0, 0.5]), v0=np.array([0.0, 0.2, 1.0]))
    dt = 1.0 / 30.0
    for i in range(5):
        rt.update(_obs(target.position_at(i * dt), i * dt))
    assert rt.initialized
    # Two None misses with a tiny coast window -> reacquire (reset).
    rt.update(None)
    out = rt.update(None)
    assert out is None
    assert not rt.initialized


def test_robusttracker_reset() -> None:
    rt = RobustTracker(min_confidence=0.3)
    rt.update(_obs([0.3, 0.0, 0.5], 0.0))
    assert rt.initialized
    rt.reset()
    assert not rt.initialized
    assert rt.state is None
    assert not rt.coasting
