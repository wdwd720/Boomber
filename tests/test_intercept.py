import numpy as np

from boomber.config import InterceptConfig
from boomber.intercept import solve_intercept
from boomber.predict import position_at
from boomber.types import TrackState


def _cfg(**kw):
    base = dict(launch_speed_mps=6.0, arm_reach_m=0.45, throw_latency_s=0.1, t_max=2.0)
    base.update(kw)
    return InterceptConfig(**base)


def _state(pos, vel=(0, 0, 0)):
    return TrackState(
        position=np.array(pos, float),
        velocity=np.array(vel, float),
        acceleration=np.zeros(3),
        timestamp=0.0,
    )


def test_stationary_reachable_is_feasible():
    state = _state([0.3, 0.0, 0.2])
    sol = solve_intercept(state, _cfg(), predict_mode="constant_velocity")
    assert sol.feasible, sol.reason
    assert abs(sol.turn_to_deg) < 1e-6  # y=0 => bearing 0
    # intercept point lies on the (constant-velocity) predicted path
    pred = position_at(state, sol.intercept_time, mode="constant_velocity")
    assert np.linalg.norm(sol.intercept_point - pred) < 1e-6
    assert sol.launch_speed <= 6.0 * 1.10 + 1e-6


def test_far_target_is_infeasible_but_still_aims():
    state = _state([2.0, 0.0, 0.2])
    sol = solve_intercept(state, _cfg(), predict_mode="constant_velocity")
    assert not sol.feasible
    assert sol.reason == "out of reach"
    assert abs(sol.turn_to_deg) < 1e-6  # still points at the target's bearing


def test_moving_target_is_led():
    # Target crossing left (+y) in front of the arm.
    state = _state([0.3, -0.2, 0.2], vel=[0.0, 0.6, 0.0])
    sol = solve_intercept(state, _cfg(), predict_mode="constant_velocity")
    assert sol.feasible, sol.reason
    # intercept is ahead of the current position (target moved +y by intercept time)
    assert sol.intercept_point[1] > state.position[1]
    # turn_to should lead toward the +y side relative to the current bearing
    from boomber import geometry

    assert sol.turn_to_deg > geometry.bearing_deg(state.position)


def test_grounded_target_reports_no_prediction():
    state = _state([0.3, 0.0, -1.0])  # below floor
    sol = solve_intercept(state, _cfg(), predict_mode="constant_velocity")
    assert not sol.feasible
