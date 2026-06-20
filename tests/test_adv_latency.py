"""Tests for boomber.advanced.latency.LatencyCompensator (deterministic, hardware-free)."""

from __future__ import annotations

import numpy as np

from boomber.advanced.latency import LatencyCompensator
from boomber.synthetic import gravity_vector
from boomber.types import TrackState


def _state(pos, vel, accel=(0.0, 0.0, 0.0), t=0.0, with_cov=False):
    cov = np.eye(9) if with_cov else None
    return TrackState(
        position=np.asarray(pos, float),
        velocity=np.asarray(vel, float),
        acceleration=np.asarray(accel, float),
        timestamp=float(t),
        covariance=cov,
    )


def test_import_is_safe():
    # Module must import with only the installed deps (no heavy top-level imports).
    import boomber.advanced.latency as m  # noqa: F401


def test_initial_estimate_clamped():
    comp = LatencyCompensator(latency_s=2.0, max_latency_s=0.5)
    assert comp.latency_s == 0.5


def test_observe_latency_first_sample_seeds_estimate():
    comp = LatencyCompensator(latency_s=0.0, ema_alpha=0.3)
    est = comp.observe_latency(0.10)
    # First sample (uninitialized) should take the value directly, not EMA-blend toward 0.
    assert est == 0.10
    assert comp.latency_s == 0.10


def test_observe_latency_ema_converges_to_known_delay():
    comp = LatencyCompensator(latency_s=0.0, ema_alpha=0.3, max_latency_s=1.0)
    target = 0.080
    for _ in range(200):
        comp.observe_latency(target)
    assert abs(comp.latency_s - target) < 1e-6


def test_observe_latency_clamps_outliers():
    comp = LatencyCompensator(latency_s=0.0, max_latency_s=0.2)
    assert comp.observe_latency(5.0) == 0.2  # clamped high
    comp2 = LatencyCompensator(latency_s=0.0, max_latency_s=0.2)
    assert comp2.observe_latency(-1.0) == 0.0  # negative floored


def test_compensate_shifts_position_by_v_times_latency_constant_velocity():
    lat = 0.1
    comp = LatencyCompensator(latency_s=lat, mode="constant_velocity")
    v = np.array([1.0, -2.0, 0.5])
    s = _state(pos=[0.0, 0.0, 1.0], vel=v, accel=[0.0, 0.0, -9.81], t=10.0)
    out = comp.compensate(s)
    expected_pos = s.position + v * lat
    assert np.allclose(out.position, expected_pos)
    # Constant-velocity ignores acceleration: velocity unchanged, timestamp advanced.
    assert np.allclose(out.velocity, v)
    assert abs(out.timestamp - (10.0 + lat)) < 1e-9


def test_compensate_gravity_advances_velocity_and_position():
    lat = 0.2
    comp = LatencyCompensator(latency_s=lat, mode="gravity", gravity=9.81)
    p0 = np.array([0.3, -0.3, 0.8])
    v0 = np.array([0.05, 1.0, 0.5])
    s = _state(pos=p0, vel=v0, accel=[0.0, 0.0, 0.0], t=5.0)
    out = comp.compensate(s)
    g = gravity_vector(9.81)
    expected_pos = p0 + v0 * lat + 0.5 * g * lat * lat
    expected_vel = v0 + g * lat
    assert np.allclose(out.position, expected_pos)
    assert np.allclose(out.velocity, expected_vel)
    assert abs(out.timestamp - (5.0 + lat)) < 1e-9


def test_compensate_extra_s_adds_to_latency():
    comp = LatencyCompensator(latency_s=0.1, mode="constant_velocity")
    v = np.array([2.0, 0.0, 0.0])
    s = _state(pos=[0.0, 0.0, 0.0], vel=v, t=0.0)
    out = comp.compensate(s, extra_s=0.05)
    assert np.allclose(out.position, v * 0.15)
    assert abs(out.timestamp - 0.15) < 1e-9


def test_compensate_zero_latency_is_independent_copy():
    comp = LatencyCompensator(latency_s=0.0, mode="gravity")
    s = _state(pos=[1.0, 2.0, 3.0], vel=[1.0, 0.0, 0.0], t=0.0, with_cov=True)
    out = comp.compensate(s)
    assert np.allclose(out.position, s.position)
    assert out.timestamp == s.timestamp
    # Must not alias the input arrays.
    out.position[0] = 99.0
    assert s.position[0] == 1.0
    assert out.covariance is not None and out.covariance is not s.covariance


def test_compensate_preserves_acceleration_and_covariance():
    comp = LatencyCompensator(latency_s=0.1, mode="measured")
    accel = np.array([0.0, 0.0, -9.81])
    s = _state(pos=[0.0, 0.0, 1.0], vel=[1.0, 0.0, 0.0], accel=accel, t=0.0, with_cov=True)
    out = comp.compensate(s)
    assert np.allclose(out.acceleration, accel)
    assert out.covariance is not None
    # measured mode advances velocity by the state's own acceleration.
    assert np.allclose(out.velocity, s.velocity + accel * 0.1)


def test_timer_feeds_observe_latency():
    comp = LatencyCompensator(latency_s=0.0, ema_alpha=1.0, max_latency_s=10.0)
    fake = [0.0]

    # Monkeypatch perf_counter via the module to keep the test deterministic & instant.
    import boomber.advanced.latency as m

    orig = m.time.perf_counter
    seq = iter([0.0, 0.123])
    m.time.perf_counter = lambda: next(seq)
    try:
        with comp.timer():
            pass
    finally:
        m.time.perf_counter = orig
    assert abs(comp.latency_s - 0.123) < 1e-9
    _ = fake  # silence linters


def test_observe_capture_uses_absolute_timestamps():
    comp = LatencyCompensator(latency_s=0.0, ema_alpha=1.0, max_latency_s=10.0)
    est = comp.observe_capture(capture_time=100.0, act_time=100.07)
    assert abs(est - 0.07) < 1e-9


def test_satisfies_compensation_monotonic_in_latency():
    v = np.array([3.0, 0.0, 0.0])
    s = _state(pos=[0.0, 0.0, 0.0], vel=v, t=0.0)
    near = LatencyCompensator(latency_s=0.05, mode="constant_velocity").compensate(s)
    far = LatencyCompensator(latency_s=0.20, mode="constant_velocity").compensate(s)
    assert far.position[0] > near.position[0] > s.position[0]
