"""Minimum-jerk (quintic) joint-space trajectory generation for the SO-101 arm.

Pure numpy. Operates on ``ARM_MOTORS`` joint dicts (``"<motor>.pos"`` -> degrees). A
min-jerk move between two joint configurations is the quintic polynomial that takes each
joint from its start position/velocity/acceleration to its goal while minimising jerk; with
zero boundary velocity and acceleration this is the classic smooth "ease-in / ease-out"
profile the arm needs so the foam ball is not flung off prematurely.

The generated :class:`~boomber.advanced.contracts.JointTrajectory` carries position,
velocity and acceleration per :class:`~boomber.advanced.contracts.JointWaypoint`, sampled at
a fixed rate, ready to stream to a driver via :func:`stream_trajectory`.
"""

from __future__ import annotations

import time
from typing import Callable

import numpy as np

from boomber.advanced.contracts import (
    ARM_MOTORS,
    JointTrajectory,
    JointWaypoint,
)

__all__ = [
    "quintic_coeffs",
    "quintic_eval",
    "min_jerk_trajectory",
    "multipoint_trajectory",
    "aim_ramp",
    "stream_trajectory",
]


# --------------------------------------------------------------------------------------
# Scalar quintic primitives
# --------------------------------------------------------------------------------------
def quintic_coeffs(
    p0: float,
    pf: float,
    T: float,
    v0: float = 0.0,
    vf: float = 0.0,
    a0: float = 0.0,
    af: float = 0.0,
) -> np.ndarray:
    """Coefficients of the quintic ``p(t) = c0 + c1 t + ... + c5 t^5`` over ``[0, T]``.

    Solves the boundary-value problem for position/velocity/acceleration at both ends. The
    returned array is ordered ``[c0, c1, c2, c3, c4, c5]`` (ascending powers of ``t``). A
    non-positive ``T`` yields a constant ``pf`` (degenerate zero-duration move).
    """
    if T <= 0.0:
        return np.array([pf, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=float)

    # Lower three coefficients follow directly from the start conditions.
    c0 = float(p0)
    c1 = float(v0)
    c2 = 0.5 * float(a0)

    T2 = T * T
    T3 = T2 * T
    T4 = T3 * T
    T5 = T4 * T

    # Solve the 3x3 system for the remaining coefficients from the end conditions.
    h = pf - (c0 + c1 * T + c2 * T2)          # residual position to cover
    hv = vf - (c1 + 2.0 * c2 * T)             # residual velocity
    ha = af - (2.0 * c2)                      # residual acceleration

    M = np.array(
        [
            [T3, T4, T5],
            [3.0 * T2, 4.0 * T3, 5.0 * T4],
            [6.0 * T, 12.0 * T2, 20.0 * T3],
        ],
        dtype=float,
    )
    c3, c4, c5 = np.linalg.solve(M, np.array([h, hv, ha], dtype=float))
    return np.array([c0, c1, c2, c3, c4, c5], dtype=float)


def quintic_eval(coeffs: np.ndarray, t: float | np.ndarray):
    """Evaluate position, velocity and acceleration of a quintic at time(s) ``t``.

    ``coeffs`` is the ``[c0..c5]`` array from :func:`quintic_coeffs`. Returns
    ``(pos, vel, acc)`` as floats when ``t`` is scalar, or arrays when ``t`` is an array.
    """
    c = np.asarray(coeffs, dtype=float)
    t = np.asarray(t, dtype=float)
    powers = np.array([0, 1, 2, 3, 4, 5])

    # Position: sum c_k t^k.
    pos = sum(c[k] * t ** k for k in powers)
    # Velocity: sum k c_k t^(k-1).
    vel = sum(k * c[k] * t ** (k - 1) for k in powers if k >= 1)
    # Acceleration: sum k(k-1) c_k t^(k-2).
    acc = sum(k * (k - 1) * c[k] * t ** (k - 2) for k in powers if k >= 2)

    if np.ndim(t) == 0:
        return float(pos), float(vel), float(acc)
    return np.asarray(pos, float), np.asarray(vel, float), np.asarray(acc, float)


# --------------------------------------------------------------------------------------
# Joint-dict helpers
# --------------------------------------------------------------------------------------
def _joint_keys(*dicts: dict[str, float]) -> list[str]:
    """Ordered union of joint keys: canonical ``ARM_MOTORS`` first, then any extras."""
    seen: dict[str, None] = {}
    for k in ARM_MOTORS:
        if any(k in d for d in dicts):
            seen[k] = None
    for d in dicts:
        for k in d:
            if k not in seen:
                seen[k] = None
    return list(seen)


def _sample_times(duration: float, hz: float) -> np.ndarray:
    """Inclusive sample times over ``[0, duration]`` at ``hz`` (always >= 2 samples)."""
    if duration <= 0.0:
        return np.array([0.0], dtype=float)
    n = max(2, int(round(duration * hz)) + 1)
    return np.linspace(0.0, duration, n)


# --------------------------------------------------------------------------------------
# Trajectory generation
# --------------------------------------------------------------------------------------
def min_jerk_trajectory(
    start: dict[str, float],
    goal: dict[str, float],
    duration: float,
    hz: float = 50.0,
    start_vel: dict[str, float] | None = None,
    goal_vel: dict[str, float] | None = None,
) -> JointTrajectory:
    """Per-joint min-jerk quintic from ``start`` to ``goal`` over ``duration`` seconds.

    Samples at ``hz`` into :class:`JointWaypoint` entries with positions, velocities and
    accelerations filled (degrees, deg/s, deg/s^2). Boundary velocity/acceleration default
    to zero (rest-to-rest); pass ``start_vel``/``goal_vel`` to chain segments. Joints absent
    from ``goal`` hold their ``start`` value (and vice-versa); missing values default to 0.
    """
    if duration < 0.0:
        raise ValueError("duration must be non-negative")

    keys = _joint_keys(start, goal)
    start_vel = start_vel or {}
    goal_vel = goal_vel or {}

    # Precompute the quintic for every joint once, then sample.
    coeffs: dict[str, np.ndarray] = {}
    for k in keys:
        p0 = float(start.get(k, goal.get(k, 0.0)))
        pf = float(goal.get(k, start.get(k, 0.0)))
        v0 = float(start_vel.get(k, 0.0))
        vf = float(goal_vel.get(k, 0.0))
        coeffs[k] = quintic_coeffs(p0, pf, duration, v0=v0, vf=vf)

    times = _sample_times(duration, hz)
    waypoints: list[JointWaypoint] = []
    for t in times:
        pos: dict[str, float] = {}
        vel: dict[str, float] = {}
        acc: dict[str, float] = {}
        for k in keys:
            p, v, a = quintic_eval(coeffs[k], t)
            pos[k] = p
            vel[k] = v
            acc[k] = a
        waypoints.append(
            JointWaypoint(t=float(t), positions=pos, velocities=vel, accelerations=acc)
        )

    return JointTrajectory(waypoints=waypoints, duration=float(max(duration, 0.0)), hz=hz)


def multipoint_trajectory(
    waypoints: list[dict[str, float]],
    segment_durations: list[float],
    hz: float = 50.0,
) -> JointTrajectory:
    """Chain min-jerk segments through ordered joint dicts (zero velocity at via points).

    ``waypoints`` are the via configurations; ``segment_durations`` has one entry per
    segment (so ``len(segment_durations) == len(waypoints) - 1``). The trajectory rests
    momentarily (zero velocity/acceleration) at every via point. Returns a single
    :class:`JointTrajectory` whose waypoint times are absolute from the start; the duplicated
    boundary sample between consecutive segments is dropped so time is strictly increasing.
    """
    if len(waypoints) < 2:
        raise ValueError("multipoint_trajectory needs at least 2 waypoints")
    if len(segment_durations) != len(waypoints) - 1:
        raise ValueError(
            "segment_durations must have len(waypoints) - 1 entries "
            f"(got {len(segment_durations)} for {len(waypoints)} waypoints)"
        )

    all_wps: list[JointWaypoint] = []
    t_offset = 0.0
    for i, dur in enumerate(segment_durations):
        seg = min_jerk_trajectory(waypoints[i], waypoints[i + 1], dur, hz=hz)
        for j, wp in enumerate(seg.waypoints):
            # Drop the first sample of every segment after the first to avoid a duplicate
            # boundary time/position with the previous segment's last sample.
            if i > 0 and j == 0:
                continue
            all_wps.append(
                JointWaypoint(
                    t=float(t_offset + wp.t),
                    positions=wp.positions,
                    velocities=wp.velocities,
                    accelerations=wp.accelerations,
                )
            )
        t_offset += float(dur)

    return JointTrajectory(waypoints=all_wps, duration=float(t_offset), hz=hz)


def aim_ramp(
    motor: str,
    start_deg: float,
    goal_deg: float,
    duration: float,
    hz: float = 50.0,
) -> JointTrajectory:
    """Smooth single-joint min-jerk move (rest-to-rest) for ``motor`` from start to goal.

    Convenience wrapper for slewing one joint (e.g. ``"shoulder_pan.pos"`` to follow a new
    bearing) without jerk. The resulting trajectory contains only ``motor``.
    """
    return min_jerk_trajectory(
        {motor: float(start_deg)}, {motor: float(goal_deg)}, duration, hz=hz
    )


# --------------------------------------------------------------------------------------
# Streaming
# --------------------------------------------------------------------------------------
def stream_trajectory(
    driver,
    traj: JointTrajectory,
    send: Callable[[dict[str, float]], None] | None = None,
    sleep: Callable[[float], None] | None = None,
) -> None:
    """Play ``traj`` by emitting each waypoint's positions, paced by inter-sample dt.

    ``send`` receives one ``{"<motor>.pos": deg}`` dict per waypoint; it defaults to
    ``driver.send_action`` if present, else ``driver.aim`` is *not* assumed (raises if no
    sink is available). ``sleep`` is injectable for deterministic tests (default
    :func:`time.sleep`); it is called with the gap to the next waypoint and never with the
    final (trailing) waypoint.
    """
    if send is None:
        if hasattr(driver, "send_action"):
            send = driver.send_action  # LeRobot-style sink
        else:
            raise TypeError(
                "stream_trajectory needs a `send` callable or a driver with send_action()"
            )
    if sleep is None:
        sleep = time.sleep

    wps = traj.waypoints
    for i, wp in enumerate(wps):
        send(dict(wp.positions))
        if i + 1 < len(wps):
            dt = wps[i + 1].t - wp.t
            if dt > 0.0:
                sleep(dt)
