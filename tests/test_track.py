import numpy as np

from boomber.synthetic import SyntheticBallisticTarget
from boomber.track import TargetTracker
from boomber.types import Observation3D


def _run(noise_std, seed=0, fps=60.0, duration=0.6, g=9.81):
    rng = np.random.default_rng(seed)
    target = SyntheticBallisticTarget(
        p0=np.array([0.3, -0.3, 0.8]), v0=np.array([0.05, 1.0, 0.5]), g=g
    )
    tracker = TargetTracker(measurement_var=max(noise_std**2, 1e-6))
    dt = 1.0 / fps
    n = int(duration * fps)
    state = None
    for i in range(n):
        t = i * dt
        p = target.position_at(t) + rng.normal(0, noise_std, 3)
        state = tracker.update(Observation3D(position=p, timestamp=t))
    return target, state, (n - 1) * dt


def test_recovers_velocity():
    target, state, t_end = _run(noise_std=0.003)
    true_v = target.velocity_at(t_end)
    err = np.linalg.norm(state.velocity - true_v)
    assert err < 0.25, f"velocity error too large: {err:.3f} (v={state.velocity}, true={true_v})"


def test_recovers_gravity_acceleration():
    _, state, _ = _run(noise_std=0.003)
    # vertical acceleration should approach -g; horizontal accel near 0
    assert abs(state.acceleration[2] + 9.81) < 3.0, f"az={state.acceleration[2]:.2f}"
    assert abs(state.acceleration[0]) < 3.0
    assert abs(state.acceleration[1]) < 3.0


def test_long_gap_resets():
    tracker = TargetTracker()
    s1 = tracker.update(Observation3D(position=np.array([0.0, 0.0, 0.0]), timestamp=0.0))
    # large jump in time -> filter reinitializes at the new measurement
    s2 = tracker.update(Observation3D(position=np.array([1.0, 1.0, 1.0]), timestamp=5.0))
    assert np.allclose(s2.position, [1.0, 1.0, 1.0], atol=1e-6)
    assert np.linalg.norm(s2.velocity) < 1e-6
