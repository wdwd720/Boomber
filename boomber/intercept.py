"""Interception solver: where to aim and when to throw.

Given the target's smoothed kinematic state, search over candidate flight times for the
earliest moment at which the arm's *own* thrown projectile (also ballistic) can meet the
target inside the arm's reach. Returns an :class:`InterceptSolution` with the base-yaw
command ``turn_to`` and a release time.

Latency model: a throw triggered "now" (``state.timestamp``) does not release until
``now + throw_latency``. So for an intercept at ``now + tau``, the projectile's flight time
is ``tau - throw_latency``; that shrinking budget is what makes far/late intercepts
infeasible. Even when no throw is feasible, ``turn_to`` is still set to track the target's
closest approach so the arm keeps aiming (Tier T1 always works).
"""

from __future__ import annotations

import numpy as np

from boomber import geometry, predict
from boomber.config import InterceptConfig
from boomber.types import InterceptSolution, TrackState, Vec3


def _launch_velocity(
    launch_point: np.ndarray, target_point: np.ndarray, flight: float, g_vec: np.ndarray
) -> np.ndarray:
    """Projectile launch velocity to travel launch->target in ``flight`` s under gravity."""
    return (target_point - launch_point - 0.5 * g_vec * flight * flight) / flight


def solve_intercept(
    state: TrackState,
    cfg: InterceptConfig,
    launch_point: Vec3 | None = None,
    predict_mode: str = "gravity",
    speed_tolerance: float = 1.10,
    ground_z: float = -0.05,
) -> InterceptSolution:
    """Earliest feasible throw-to-intercept solution for ``state``."""
    if launch_point is None:
        launch_point = np.zeros(3)
    launch_point = np.asarray(launch_point, float)
    g_vec = np.array([0.0, 0.0, -cfg.gravity])

    taus = np.arange(cfg.t_min, cfg.t_max + 1e-9, cfg.t_step)

    best: dict | None = None  # earliest feasible
    nearest: dict | None = None  # closest horizontal approach (for fallback aim)

    for tau in taus:
        T = state.timestamp + tau
        target_point = predict.position_at(state, T, mode=predict_mode, gravity=cfg.gravity)
        if target_point[2] < ground_z:
            continue  # target has hit the floor

        dx = target_point[0] - launch_point[0]
        dy = target_point[1] - launch_point[1]
        horiz = float(np.hypot(dx, dy))

        # Track nearest reachable approach for fallback aiming.
        if nearest is None or horiz < nearest["horiz"]:
            nearest = {"horiz": horiz, "point": target_point, "tau": float(tau)}

        flight = tau - cfg.throw_latency_s
        if flight < cfg.t_min:
            continue  # not enough time to release and fly
        if not (cfg.arm_min_reach_m <= horiz <= cfg.arm_reach_m):
            continue  # outside the arm's horizontal reach

        v_p = _launch_velocity(launch_point, target_point, flight, g_vec)
        launch_speed = float(np.linalg.norm(v_p))
        if launch_speed > cfg.launch_speed_mps * speed_tolerance:
            continue  # arm cannot throw that fast

        if best is None:  # taus ascending => first feasible is earliest
            best = {
                "tau": float(tau),
                "T": float(T),
                "point": target_point,
                "v_p": v_p,
                "launch_speed": launch_speed,
            }
            break

    if best is not None:
        v_p = best["v_p"]
        elev = float(np.degrees(np.arctan2(v_p[2], np.hypot(v_p[0], v_p[1]))))
        return InterceptSolution(
            feasible=True,
            turn_to_deg=geometry.bearing_deg(best["point"]),
            elevation_deg=elev,
            intercept_point=best["point"],
            intercept_time=best["T"],
            throw_time=state.timestamp,  # trigger now; releases after throw_latency
            launch_speed=best["launch_speed"],
            reason="",
        )

    # Infeasible: still aim at the predicted closest approach so the arm tracks.
    if nearest is not None:
        pt = nearest["point"]
        reason = (
            "out of reach" if nearest["horiz"] > cfg.arm_reach_m else "no feasible throw"
        )
        return InterceptSolution(
            feasible=False,
            turn_to_deg=geometry.bearing_deg(pt),
            elevation_deg=geometry.elevation_deg(pt),
            intercept_point=None,
            intercept_time=None,
            throw_time=None,
            launch_speed=0.0,
            reason=reason,
        )

    # No usable prediction at all (e.g. target already on the floor).
    return InterceptSolution(
        feasible=False,
        turn_to_deg=geometry.bearing_deg(state.position),
        reason="no valid target prediction",
    )
