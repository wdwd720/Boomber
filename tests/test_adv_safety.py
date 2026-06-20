"""Tests for boomber.advanced.safety.SafetyLayer (deterministic, hardware-free).

Uses a controllable fake clock so rate-limiting and watchdog timing are exact, and a fake
inner ArmDriver that records every delegated call so we can assert what reached the hardware.
"""

from __future__ import annotations

import numpy as np

from boomber.advanced.safety import SafetyLayer, SafetyLimits
from boomber.arm.driver import ArmDriver
from boomber.arm.sim_driver import SimDriver
from boomber.config import ArmConfig
from boomber.types import ArmState, InterceptSolution


# --------------------------------------------------------------------------------------
# Test doubles
# --------------------------------------------------------------------------------------
class FakeClock:
    """Monotonic clock under test control. ``advance`` moves time forward; call returns now."""

    def __init__(self, t: float = 0.0) -> None:
        self.t = float(t)

    def advance(self, dt: float) -> None:
        self.t += float(dt)

    def __call__(self) -> float:
        return self.t


class FakeDriver(ArmDriver):
    """Records every delegated command so the wrapper's behaviour is observable."""

    name = "fake"

    def __init__(self) -> None:
        self.connected = False
        self.homed = 0
        self.disconnected = 0
        self.aims: list[float] = []
        self.throws: list[InterceptSolution | None] = []

    def connect(self) -> None:
        self.connected = True

    def home(self) -> None:
        self.homed += 1

    def aim(self, turn_to_deg: float) -> None:
        self.aims.append(turn_to_deg)

    def throw(self, solution: InterceptSolution | None = None) -> None:
        self.throws.append(solution)

    def get_state(self) -> ArmState:
        return ArmState(base_yaw_deg=self.aims[-1] if self.aims else 0.0)

    def disconnect(self) -> None:
        self.disconnected += 1


def _layer(clock: FakeClock, **limit_kw):
    limits = SafetyLimits(**limit_kw) if limit_kw else None
    inner = FakeDriver()
    layer = SafetyLayer(inner, limits=limits, clock=clock)
    return layer, inner


# --------------------------------------------------------------------------------------
# Import safety
# --------------------------------------------------------------------------------------
def test_import_is_safe():
    import boomber.advanced.safety as m  # noqa: F401


def test_is_armdriver_and_satisfies_abc():
    layer, _ = _layer(FakeClock())
    assert isinstance(layer, ArmDriver)


# --------------------------------------------------------------------------------------
# Delegation passthrough
# --------------------------------------------------------------------------------------
def test_delegates_lifecycle_calls():
    clock = FakeClock()
    layer, inner = _layer(clock)
    layer.connect()
    layer.home()
    layer.disconnect()
    assert inner.connected is True
    assert inner.homed == 1
    assert inner.disconnected == 1


def test_get_state_delegates():
    clock = FakeClock()
    layer, inner = _layer(clock, watchdog_s=100.0)
    layer.connect()
    layer.aim(12.0)
    st = layer.get_state()
    assert isinstance(st, ArmState)
    assert st.base_yaw_deg == 12.0


def test_context_manager_connects_and_disconnects():
    clock = FakeClock()
    inner = FakeDriver()
    with SafetyLayer(inner, clock=clock) as layer:
        assert inner.connected is True
        assert isinstance(layer, SafetyLayer)
    assert inner.disconnected == 1


# --------------------------------------------------------------------------------------
# Clamping
# --------------------------------------------------------------------------------------
def test_aim_clamps_above_max():
    clock = FakeClock()
    layer, inner = _layer(clock, pan_min_deg=-50.0, pan_max_deg=50.0, watchdog_s=100.0)
    layer.connect()
    layer.aim(200.0)
    assert inner.aims[-1] == 50.0


def test_aim_clamps_below_min():
    clock = FakeClock()
    layer, inner = _layer(clock, pan_min_deg=-50.0, pan_max_deg=50.0, watchdog_s=100.0)
    layer.connect()
    layer.aim(-999.0)
    assert inner.aims[-1] == -50.0


def test_aim_within_limits_passes_through():
    clock = FakeClock()
    layer, inner = _layer(clock, pan_min_deg=-100.0, pan_max_deg=100.0, watchdog_s=100.0)
    layer.connect()
    layer.aim(30.0)
    assert inner.aims[-1] == 30.0


def test_limits_default_from_arm_config():
    clock = FakeClock()
    inner = FakeDriver()
    arm = ArmConfig(pan_min_deg=-25.0, pan_max_deg=25.0)
    layer = SafetyLayer(inner, arm_cfg=arm, clock=clock)
    layer.connect()
    layer.aim(90.0)
    assert inner.aims[-1] == 25.0


# --------------------------------------------------------------------------------------
# Rate limiting
# --------------------------------------------------------------------------------------
def test_first_aim_not_rate_limited():
    # The very first command after connect has no previous reference, so a big jump is
    # allowed (subject only to clamping).
    clock = FakeClock()
    layer, inner = _layer(clock, max_pan_rate_dps=10.0, watchdog_s=100.0)
    layer.connect()
    layer.aim(80.0)
    assert inner.aims[-1] == 80.0


def test_rate_limit_caps_step():
    # 100 deg/s; second aim issued 0.1 s later -> max step 10 deg.
    clock = FakeClock()
    layer, inner = _layer(clock, max_pan_rate_dps=100.0, watchdog_s=100.0)
    layer.connect()
    layer.aim(0.0)
    clock.advance(0.1)
    layer.aim(90.0)  # wants +90, but capped to +10
    assert inner.aims[-1] == 10.0


def test_rate_limit_negative_direction():
    clock = FakeClock()
    layer, inner = _layer(clock, max_pan_rate_dps=100.0, watchdog_s=100.0)
    layer.connect()
    layer.aim(0.0)
    clock.advance(0.05)  # max step 5 deg
    layer.aim(-90.0)
    assert inner.aims[-1] == -5.0


def test_rate_limit_allows_small_moves_fully():
    clock = FakeClock()
    layer, inner = _layer(clock, max_pan_rate_dps=100.0, watchdog_s=100.0)
    layer.connect()
    layer.aim(0.0)
    clock.advance(0.1)  # max step 10 deg
    layer.aim(3.0)  # within budget -> exact
    assert inner.aims[-1] == 3.0


def test_rate_limit_converges_over_multiple_steps():
    clock = FakeClock()
    layer, inner = _layer(clock, max_pan_rate_dps=100.0, watchdog_s=100.0)
    layer.connect()
    layer.aim(0.0)
    target = 35.0
    for _ in range(10):
        clock.advance(0.1)  # 10 deg per step
        layer.aim(target)
    assert inner.aims[-1] == target  # eventually reaches the target
    # Each emitted step moved at most 10 deg.
    deltas = np.diff([a for a in inner.aims])
    assert np.all(np.abs(deltas) <= 10.0 + 1e-9)


def test_rate_limit_respects_clamp_after_stepping():
    # Stepping toward an out-of-range request must never exceed the clamp.
    clock = FakeClock()
    layer, inner = _layer(
        clock, pan_min_deg=-20.0, pan_max_deg=20.0, max_pan_rate_dps=1000.0, watchdog_s=100.0
    )
    layer.connect()
    layer.aim(0.0)
    clock.advance(1.0)  # huge step budget
    layer.aim(500.0)
    assert inner.aims[-1] == 20.0


# --------------------------------------------------------------------------------------
# E-stop
# --------------------------------------------------------------------------------------
def test_estop_blocks_throw():
    clock = FakeClock()
    layer, inner = _layer(clock, watchdog_s=100.0)
    layer.connect()
    layer.estop()
    layer.throw(InterceptSolution(feasible=True))
    assert inner.throws == []
    assert layer.tripped is True


def test_estop_blocks_aim():
    clock = FakeClock()
    layer, inner = _layer(clock, watchdog_s=100.0)
    layer.connect()
    layer.aim(10.0)
    layer.estop()
    layer.aim(30.0)
    assert inner.aims == [10.0]  # the post-estop aim never reached the driver


def test_reset_restores_motion():
    clock = FakeClock()
    layer, inner = _layer(clock, watchdog_s=100.0)
    layer.connect()
    layer.estop()
    layer.reset()
    assert layer.tripped is False
    layer.aim(15.0)
    layer.throw(InterceptSolution(feasible=True))
    assert inner.aims == [15.0]
    assert len(inner.throws) == 1


# --------------------------------------------------------------------------------------
# Watchdog
# --------------------------------------------------------------------------------------
def test_watchdog_blocks_throw_when_stale():
    clock = FakeClock()
    layer, inner = _layer(clock, watchdog_s=1.0)
    layer.connect()
    layer.aim(5.0)  # feeds watchdog at t=0
    clock.advance(2.0)  # exceed watchdog window
    assert layer.tripped is True
    layer.throw(InterceptSolution(feasible=True))
    assert inner.throws == []


def test_watchdog_allows_throw_when_fresh():
    clock = FakeClock()
    layer, inner = _layer(clock, watchdog_s=1.0)
    layer.connect()
    layer.aim(5.0)
    clock.advance(0.5)  # still within window
    assert layer.tripped is False
    layer.throw(InterceptSolution(feasible=True))
    assert len(inner.throws) == 1


def test_poke_watchdog_keeps_alive():
    clock = FakeClock()
    layer, inner = _layer(clock, watchdog_s=1.0)
    layer.connect()
    clock.advance(0.9)
    layer.poke_watchdog()
    clock.advance(0.9)  # 0.9 since last poke -> still alive
    assert layer.tripped is False
    layer.throw(InterceptSolution(feasible=True))
    assert len(inner.throws) == 1


def test_aim_feeds_watchdog():
    # A fresh aim should refresh the watchdog so a subsequent in-window throw goes through.
    clock = FakeClock()
    layer, inner = _layer(clock, watchdog_s=1.0)
    layer.connect()
    clock.advance(2.0)  # watchdog would be stale now
    assert layer.tripped is True
    layer.aim(0.0)  # refreshes watchdog
    assert layer.tripped is False
    layer.throw(InterceptSolution(feasible=True))
    assert len(inner.throws) == 1


# --------------------------------------------------------------------------------------
# Works wrapping the real SimDriver
# --------------------------------------------------------------------------------------
def test_wraps_real_sim_driver():
    clock = FakeClock()
    inner = SimDriver(ArmConfig(pan_min_deg=-40.0, pan_max_deg=40.0))
    layer = SafetyLayer(inner, limits=SafetyLimits(pan_min_deg=-40.0, pan_max_deg=40.0,
                                                   watchdog_s=100.0), clock=clock)
    layer.connect()
    layer.aim(200.0)  # clamped by safety layer to 40
    # SimDriver maps the (already-clamped) bearing through pan_command; commanded bearing
    # should not exceed the configured envelope.
    assert inner.commanded_bearing <= 40.0 + 1e-9
    layer.throw(InterceptSolution(feasible=True))
    assert len(inner.throws) == 1
