"""The :class:`ArmDriver` interface — the seam between targeting and hardware.

Everything upstream (perception → intercept) speaks to this ABC, so the same pipeline runs
against the on-screen :class:`~boomber.arm.sim_driver.SimDriver` (no hardware), the real
:class:`~boomber.arm.so101_driver.SO101Driver`, or the learned
:class:`~boomber.arm.policy_driver.PolicyDriver` by swapping one object.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from boomber.types import ArmState, InterceptSolution


class ArmDriver(ABC):
    """Abstract base for anything that can aim and throw."""

    name: str = "arm"

    @abstractmethod
    def connect(self) -> None:
        """Open the connection / window and prepare for commands."""

    @abstractmethod
    def home(self) -> None:
        """Move to the ready pose: base at 0 deg, ball loaded, gripper closed."""

    @abstractmethod
    def aim(self, turn_to_deg: float) -> None:
        """Rotate the base toward ``turn_to_deg`` (arm-frame bearing, 0 = forward).

        Implementations clamp to the configured pan limits. Should be cheap enough to call
        every control cycle for live tracking.
        """

    @abstractmethod
    def throw(self, solution: InterceptSolution | None = None) -> None:
        """Execute the launch (e.g. fast flick + timed gripper release).

        ``solution`` is optional context (intercept point / launch speed) for drivers that
        adapt the motion; the scripted driver may ignore it.
        """

    @abstractmethod
    def get_state(self) -> ArmState:
        """Return the current reported arm state."""

    @abstractmethod
    def disconnect(self) -> None:
        """Release the connection / close the window."""

    # Context-manager sugar so callers can `with make_driver(...) as arm:`.
    def __enter__(self) -> "ArmDriver":
        self.connect()
        return self

    def __exit__(self, *exc) -> None:
        self.disconnect()
