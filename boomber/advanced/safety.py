"""Safety decorator for any :class:`~boomber.arm.driver.ArmDriver`.

:class:`SafetyLayer` wraps an inner driver and presents the exact same ``ArmDriver`` ABC,
delegating ``connect/home/get_state/disconnect`` straight through while interposing on the
two motion commands:

* :meth:`SafetyLayer.aim` — clamps ``turn_to_deg`` to the configured pan limits and
  *rate-limits* how far the commanded bearing may move per call (``max_pan_rate_dps`` times
  the wall-clock ``dt`` between calls), so a large jump is split into a capped step instead
  of being issued at once. Every accepted command also feeds the watchdog.
* :meth:`SafetyLayer.throw` — refused while the layer is e-stopped or while the watchdog has
  expired (no recent command), otherwise delegated.

An :meth:`SafetyLayer.estop` latches a stop that makes ``aim``/``throw`` no-ops until
:meth:`SafetyLayer.reset`. The watchdog (``watchdog_s``) trips when no command/poke has been
seen within the timeout; a tripped layer holds (refuses throw, freezes aim) until poked or
a fresh aim is issued. Pure stdlib + the injectable ``clock`` keep this deterministic and
hardware-free for tests.

Coordinate convention is unchanged from the core: ``turn_to_deg`` is the arm-frame base
bearing (0 = forward, positive = left), in degrees.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from boomber.arm.driver import ArmDriver
from boomber.config import ArmConfig
from boomber.types import ArmState, InterceptSolution, now


@dataclass
class SafetyLimits:
    """Envelope enforced by :class:`SafetyLayer`.

    * ``pan_min_deg`` / ``pan_max_deg`` — hard clamp on the commanded bearing (degrees).
    * ``max_pan_rate_dps`` — maximum change in commanded bearing per second; the per-call
      cap is ``max_pan_rate_dps * dt`` where ``dt`` is the wall-clock gap since the last
      accepted ``aim`` (so the first command after connecting is unconstrained by rate).
    * ``watchdog_s`` — if no command/poke arrives within this window the watchdog trips and
      motion is held until refreshed.
    """

    pan_min_deg: float = -100.0
    pan_max_deg: float = 100.0
    max_pan_rate_dps: float = 400.0
    watchdog_s: float = 1.0


class SafetyLayer(ArmDriver):
    """An :class:`ArmDriver` that wraps another driver and enforces a :class:`SafetyLimits`.

    The wrapper is itself a valid ``ArmDriver`` (same ABC), so it is a drop-in replacement
    anywhere a driver is expected — pipeline code never needs to know it is wrapped.
    """

    name = "safety"

    def __init__(
        self,
        inner: ArmDriver,
        limits: SafetyLimits | None = None,
        arm_cfg: ArmConfig | None = None,
        clock: Callable[[], float] = now,
    ) -> None:
        self.inner = inner
        self.arm_cfg = arm_cfg
        self._clock = clock

        # Resolve the pan limits: explicit SafetyLimits win, but if none were given fall
        # back to the arm config's pan limits so the envelope matches the hardware.
        if limits is None:
            limits = SafetyLimits()
            if arm_cfg is not None:
                limits.pan_min_deg = arm_cfg.pan_min_deg
                limits.pan_max_deg = arm_cfg.pan_max_deg
        self.limits = limits

        self._estopped: bool = False
        # Last commanded bearing (for rate limiting). ``None`` until the first aim.
        self._last_cmd_deg: float | None = None
        # Wall-clock time of the last accepted aim (for the per-call rate cap).
        self._last_aim_t: float | None = None
        # Time of the most recent command/poke (watchdog feed).
        self._last_feed_t: float | None = None

    # -- delegated ArmDriver interface ---------------------------------------
    def connect(self) -> None:
        self.inner.connect()
        # Connecting (re)starts the watchdog so the first throw isn't immediately held.
        self._feed_watchdog()

    def home(self) -> None:
        self.inner.home()
        # Homing is an explicit, known-safe motion: re-seat rate-limit state to home (0 deg)
        # and refresh the watchdog.
        self._last_cmd_deg = 0.0
        self._last_aim_t = self._clock()
        self._feed_watchdog()

    def get_state(self) -> ArmState:
        return self.inner.get_state()

    def disconnect(self) -> None:
        self.inner.disconnect()

    # -- guarded motion commands ---------------------------------------------
    def aim(self, turn_to_deg: float) -> None:
        """Clamp, rate-limit, then delegate to ``inner.aim``.

        No-op while e-stopped. The commanded bearing is first clamped to the pan limits,
        then limited so it moves no more than ``max_pan_rate_dps * dt`` from the previous
        accepted command. Any accepted (non-estopped) call feeds the watchdog, since issuing
        an aim is evidence the controller is alive.
        """
        if self._estopped:
            return

        t = self._clock()
        # Always feed the watchdog on a live aim command (even if the resulting motion is
        # zero) — the controller is demonstrably active.
        self._last_feed_t = t

        target = self._clamp(turn_to_deg)

        if self._last_cmd_deg is None or self._last_aim_t is None:
            # First command since connect/home: no previous reference to rate-limit against.
            cmd = target
        else:
            dt = t - self._last_aim_t
            if dt < 0.0:
                dt = 0.0
            max_step = self.limits.max_pan_rate_dps * dt
            delta = target - self._last_cmd_deg
            if abs(delta) > max_step:
                delta = max_step if delta > 0 else -max_step
            cmd = self._last_cmd_deg + delta
            # Re-clamp after stepping (defensive; stepping toward a clamped target stays in
            # range, but clamp again so we never exceed limits regardless of rounding).
            cmd = self._clamp(cmd)

        self._last_cmd_deg = cmd
        self._last_aim_t = t
        self.inner.aim(cmd)

    def throw(self, solution: InterceptSolution | None = None) -> None:
        """Delegate to ``inner.throw`` unless e-stopped or the watchdog has expired.

        A held layer (e-stopped or stale watchdog) silently refuses the throw — the launch
        is the dangerous action, so we fail safe rather than fire blind.
        """
        if self._estopped:
            return
        if self._watchdog_expired():
            return
        self.inner.throw(solution)

    # -- safety controls ------------------------------------------------------
    def estop(self) -> None:
        """Latch the emergency stop: ``aim`` and ``throw`` become no-ops until :meth:`reset`."""
        self._estopped = True

    def reset(self) -> None:
        """Clear the e-stop and refresh the watchdog so motion is permitted again."""
        self._estopped = False
        self._feed_watchdog()

    def poke_watchdog(self) -> None:
        """Refresh the watchdog without issuing any motion (controller heartbeat)."""
        self._feed_watchdog()

    @property
    def tripped(self) -> bool:
        """True when motion is currently held: e-stopped *or* watchdog expired."""
        return self._estopped or self._watchdog_expired()

    # -- internals ------------------------------------------------------------
    def _clamp(self, deg: float) -> float:
        lo, hi = self.limits.pan_min_deg, self.limits.pan_max_deg
        return float(min(hi, max(lo, deg)))

    def _feed_watchdog(self) -> None:
        self._last_feed_t = self._clock()

    def _watchdog_expired(self) -> bool:
        if self._last_feed_t is None:
            # Never fed (e.g. not connected) -> treat as expired / held.
            return True
        return (self._clock() - self._last_feed_t) > self.limits.watchdog_s
