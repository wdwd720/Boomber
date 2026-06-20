"""Tests for boomber.advanced.trajectory_gen (min-jerk quintic joint trajectories)."""

from __future__ import annotations

import numpy as np
import pytest

from boomber.advanced.contracts import ARM_MOTORS, JointTrajectory, JointWaypoint
from boomber.advanced.trajectory_gen import (
    aim_ramp,
    min_jerk_trajectory,
    multipoint_trajectory,
    quintic_coeffs,
    quintic_eval,
    stream_trajectory,
)


def test_import_is_safe():
    # Module must import without any heavy/optional deps.
    import boomber.advanced.trajectory_gen as tg  # noqa: F401


# --------------------------------------------------------------------------------------
# Scalar quintic
# --------------------------------------------------------------------------------------
def test_quintic_endpoints_and_boundaries():
    coeffs = quintic_coeffs(p0=10.0, pf=-25.0, T=1.5, v0=0.0, vf=0.0, a0=0.0, af=0.0)

    p0, v0, a0 = quintic_eval(coeffs, 0.0)
    pf, vf, af = quintic_eval(coeffs, 1.5)

    assert p0 == pytest.approx(10.0, abs=1e-9)
    assert pf == pytest.approx(-25.0, abs=1e-9)
    assert v0 == pytest.approx(0.0, abs=1e-9)
    assert vf == pytest.approx(0.0, abs=1e-9)
    assert a0 == pytest.approx(0.0, abs=1e-9)
    assert af == pytest.approx(0.0, abs=1e-9)


def test_quintic_nonzero_boundary_conditions():
    coeffs = quintic_coeffs(p0=0.0, pf=5.0, T=2.0, v0=1.0, vf=-0.5, a0=0.3, af=-0.2)
    p0, v0, a0 = quintic_eval(coeffs, 0.0)
    pf, vf, af = quintic_eval(coeffs, 2.0)
    assert (p0, v0, a0) == pytest.approx((0.0, 1.0, 0.3), abs=1e-9)
    assert (pf, vf, af) == pytest.approx((5.0, -0.5, -0.2), abs=1e-9)


def test_quintic_eval_vectorized_matches_scalar():
    coeffs = quintic_coeffs(0.0, 3.0, 1.0)
    ts = np.linspace(0.0, 1.0, 11)
    pos, vel, acc = quintic_eval(coeffs, ts)
    assert pos.shape == ts.shape
    for i, t in enumerate(ts):
        sp, sv, sa = quintic_eval(coeffs, float(t))
        assert pos[i] == pytest.approx(sp)
        assert vel[i] == pytest.approx(sv)
        assert acc[i] == pytest.approx(sa)


def test_quintic_zero_duration_is_constant():
    coeffs = quintic_coeffs(0.0, 7.0, 0.0)
    p, v, a = quintic_eval(coeffs, 0.0)
    assert p == pytest.approx(7.0)
    assert v == pytest.approx(0.0)
    assert a == pytest.approx(0.0)


def test_quintic_velocity_derivative_consistency():
    # Numerically differentiate position; should match the analytic velocity.
    coeffs = quintic_coeffs(2.0, -4.0, 1.3)
    h = 1e-6
    for t in (0.1, 0.5, 0.9, 1.2):
        p_plus, _, _ = quintic_eval(coeffs, t + h)
        p_minus, _, _ = quintic_eval(coeffs, t - h)
        _, v, _ = quintic_eval(coeffs, t)
        assert v == pytest.approx((p_plus - p_minus) / (2 * h), rel=1e-4, abs=1e-4)


# --------------------------------------------------------------------------------------
# Joint trajectory
# --------------------------------------------------------------------------------------
def _start_goal():
    start = {
        "shoulder_pan.pos": 0.0,
        "shoulder_lift.pos": -30.0,
        "elbow_flex.pos": 60.0,
        "wrist_flex.pos": 0.0,
        "wrist_roll.pos": 0.0,
    }
    goal = {
        "shoulder_pan.pos": 45.0,
        "shoulder_lift.pos": 10.0,
        "elbow_flex.pos": -10.0,
        "wrist_flex.pos": 20.0,
        "wrist_roll.pos": -15.0,
    }
    return start, goal


def test_min_jerk_endpoints_match_exactly():
    start, goal = _start_goal()
    traj = min_jerk_trajectory(start, goal, duration=1.0, hz=50.0)
    assert isinstance(traj, JointTrajectory)
    first, last = traj.waypoints[0], traj.waypoints[-1]
    for k in ARM_MOTORS:
        assert first.positions[k] == pytest.approx(start[k], abs=1e-9)
        assert last.positions[k] == pytest.approx(goal[k], abs=1e-9)


def test_min_jerk_zero_vel_accel_at_ends():
    start, goal = _start_goal()
    traj = min_jerk_trajectory(start, goal, duration=1.0, hz=50.0)
    first, last = traj.waypoints[0], traj.waypoints[-1]
    for k in ARM_MOTORS:
        assert first.velocities[k] == pytest.approx(0.0, abs=1e-9)
        assert last.velocities[k] == pytest.approx(0.0, abs=1e-9)
        assert first.accelerations[k] == pytest.approx(0.0, abs=1e-9)
        assert last.accelerations[k] == pytest.approx(0.0, abs=1e-9)


def test_min_jerk_time_is_monotonic_and_spans_duration():
    start, goal = _start_goal()
    duration = 1.2
    traj = min_jerk_trajectory(start, goal, duration=duration, hz=50.0)
    ts = [w.t for w in traj.waypoints]
    assert ts[0] == pytest.approx(0.0)
    assert ts[-1] == pytest.approx(duration)
    assert all(b > a for a, b in zip(ts, ts[1:]))  # strictly increasing
    assert traj.duration == pytest.approx(duration)
    assert traj.hz == 50.0
    # ~hz samples per second.
    assert len(traj.waypoints) == int(round(duration * 50.0)) + 1


def test_min_jerk_position_monotonic_for_single_joint_move():
    # A rest-to-rest min-jerk move with no overshoot is monotonic in position.
    traj = min_jerk_trajectory(
        {"shoulder_pan.pos": -20.0}, {"shoulder_pan.pos": 80.0}, duration=1.0, hz=100.0
    )
    pos = [w.positions["shoulder_pan.pos"] for w in traj.waypoints]
    assert all(b >= a - 1e-9 for a, b in zip(pos, pos[1:]))
    # Midpoint of a symmetric min-jerk move sits halfway.
    mid = traj.waypoints[len(traj.waypoints) // 2].positions["shoulder_pan.pos"]
    assert mid == pytest.approx(30.0, abs=1.0)


def test_min_jerk_handles_mismatched_joint_keys():
    # Joint present only in start holds; only in goal also handled.
    traj = min_jerk_trajectory(
        {"shoulder_pan.pos": 5.0, "wrist_roll.pos": 0.0},
        {"shoulder_pan.pos": 5.0, "elbow_flex.pos": 30.0},
        duration=0.5,
        hz=40.0,
    )
    keys = set(traj.waypoints[0].positions)
    assert {"shoulder_pan.pos", "wrist_roll.pos", "elbow_flex.pos"} <= keys
    last = traj.waypoints[-1].positions
    assert last["shoulder_pan.pos"] == pytest.approx(5.0)
    assert last["elbow_flex.pos"] == pytest.approx(30.0)
    assert last["wrist_roll.pos"] == pytest.approx(0.0)  # absent in goal -> holds start


def test_min_jerk_chained_velocity_continuity():
    # Non-zero boundary velocities should be honoured exactly.
    start = {"shoulder_pan.pos": 0.0}
    goal = {"shoulder_pan.pos": 30.0}
    traj = min_jerk_trajectory(
        start, goal, duration=1.0, hz=50.0,
        start_vel={"shoulder_pan.pos": 10.0}, goal_vel={"shoulder_pan.pos": -5.0},
    )
    assert traj.waypoints[0].velocities["shoulder_pan.pos"] == pytest.approx(10.0, abs=1e-9)
    assert traj.waypoints[-1].velocities["shoulder_pan.pos"] == pytest.approx(-5.0, abs=1e-9)


def test_negative_duration_raises():
    with pytest.raises(ValueError):
        min_jerk_trajectory({"shoulder_pan.pos": 0.0}, {"shoulder_pan.pos": 1.0}, -0.1)


# --------------------------------------------------------------------------------------
# aim_ramp
# --------------------------------------------------------------------------------------
def test_aim_ramp_single_joint_endpoints_and_rest():
    traj = aim_ramp("shoulder_pan.pos", start_deg=-30.0, goal_deg=60.0, duration=0.8, hz=50.0)
    assert set(traj.waypoints[0].positions) == {"shoulder_pan.pos"}
    assert traj.waypoints[0].positions["shoulder_pan.pos"] == pytest.approx(-30.0, abs=1e-9)
    assert traj.waypoints[-1].positions["shoulder_pan.pos"] == pytest.approx(60.0, abs=1e-9)
    assert traj.waypoints[0].velocities["shoulder_pan.pos"] == pytest.approx(0.0, abs=1e-9)
    assert traj.waypoints[-1].velocities["shoulder_pan.pos"] == pytest.approx(0.0, abs=1e-9)


# --------------------------------------------------------------------------------------
# multipoint
# --------------------------------------------------------------------------------------
def test_multipoint_passes_through_via_points_and_is_monotonic_in_time():
    wps = [
        {"shoulder_pan.pos": 0.0, "elbow_flex.pos": 60.0},
        {"shoulder_pan.pos": 30.0, "elbow_flex.pos": 20.0},
        {"shoulder_pan.pos": -10.0, "elbow_flex.pos": 80.0},
    ]
    traj = multipoint_trajectory(wps, segment_durations=[0.5, 0.7], hz=50.0)
    ts = [w.t for w in traj.waypoints]
    assert all(b > a for a, b in zip(ts, ts[1:]))  # strictly increasing time
    assert ts[0] == pytest.approx(0.0)
    assert traj.duration == pytest.approx(1.2)
    assert ts[-1] == pytest.approx(1.2)

    # Endpoints hit the first and last via configurations exactly.
    for k in ("shoulder_pan.pos", "elbow_flex.pos"):
        assert traj.waypoints[0].positions[k] == pytest.approx(wps[0][k], abs=1e-9)
        assert traj.waypoints[-1].positions[k] == pytest.approx(wps[-1][k], abs=1e-9)

    # Rest at the via point (zero velocity at the segment boundary, t ~= 0.5).
    bnd = min(traj.waypoints, key=lambda w: abs(w.t - 0.5))
    assert bnd.t == pytest.approx(0.5, abs=1e-6)
    for k in ("shoulder_pan.pos", "elbow_flex.pos"):
        assert bnd.positions[k] == pytest.approx(wps[1][k], abs=1e-9)
        assert bnd.velocities[k] == pytest.approx(0.0, abs=1e-9)


def test_multipoint_validation():
    with pytest.raises(ValueError):
        multipoint_trajectory([{"shoulder_pan.pos": 0.0}], [])  # too few waypoints
    with pytest.raises(ValueError):
        multipoint_trajectory(
            [{"shoulder_pan.pos": 0.0}, {"shoulder_pan.pos": 1.0}], [0.5, 0.5]
        )  # wrong segment_durations length


# --------------------------------------------------------------------------------------
# stream_trajectory
# --------------------------------------------------------------------------------------
def test_stream_trajectory_sends_each_waypoint_and_paces():
    start, goal = _start_goal()
    traj = min_jerk_trajectory(start, goal, duration=0.4, hz=50.0)

    sent: list[dict] = []
    slept: list[float] = []

    stream_trajectory(
        driver=None,
        traj=traj,
        send=lambda d: sent.append(d),
        sleep=lambda dt: slept.append(dt),
    )

    assert len(sent) == len(traj.waypoints)
    # One sleep gap fewer than the number of waypoints (no trailing sleep).
    assert len(slept) == len(traj.waypoints) - 1
    assert all(dt > 0 for dt in slept)
    assert sum(slept) == pytest.approx(traj.duration, abs=1e-6)
    # First/last commands are the exact endpoints.
    for k in ARM_MOTORS:
        assert sent[0][k] == pytest.approx(start[k], abs=1e-9)
        assert sent[-1][k] == pytest.approx(goal[k], abs=1e-9)


def test_stream_trajectory_uses_driver_send_action():
    traj = aim_ramp("shoulder_pan.pos", 0.0, 10.0, duration=0.2, hz=50.0)

    class FakeDriver:
        def __init__(self):
            self.actions = []

        def send_action(self, d):
            self.actions.append(d)

    drv = FakeDriver()
    stream_trajectory(drv, traj, sleep=lambda dt: None)
    assert len(drv.actions) == len(traj.waypoints)
    assert drv.actions[-1]["shoulder_pan.pos"] == pytest.approx(10.0, abs=1e-9)


def test_stream_trajectory_requires_a_sink():
    traj = aim_ramp("shoulder_pan.pos", 0.0, 1.0, duration=0.1)

    class NoSink:
        pass

    with pytest.raises(TypeError):
        stream_trajectory(NoSink(), traj, sleep=lambda dt: None)
