"""Real SO-101 follower arm driver, backed by LeRobot.

Drives a physical SO-101 over the same :class:`~boomber.arm.driver.ArmDriver` seam as the
sim, so the pipeline can switch from on-screen to hardware by swapping this object in.

LeRobot (``lerobot``, ``torch`` underneath) is heavy and optional, so it is imported
*lazily* inside :meth:`connect` — ``import boomber.arm.so101_driver`` stays cheap and never
fails when the dep is absent. All motor commands are joint targets in degrees keyed by
``'<motor>.pos'`` (gripper is 0..100); see :class:`~boomber.config.ArmConfig`.
"""

from __future__ import annotations

import time

from boomber.arm.driver import ArmDriver
from boomber.config import ArmConfig
from boomber.types import ArmState, InterceptSolution, now


class SO101Driver(ArmDriver):
    """ArmDriver for a physical SO-101 follower via LeRobot."""

    name = "so101"

    def __init__(self, arm: ArmConfig):
        self.arm = arm
        self._robot = None  # lerobot SO101Follower, created in connect()
        self._joints: dict[str, float] = dict(arm.home_pose)  # running target joints
        self._last_throw_time: float | None = None
        self._yaw_bearing = 0.0
        self._is_aiming = False

    # -- helpers -------------------------------------------------------------
    def _require_robot(self):
        """Return the connected robot or raise a clear error."""
        if self._robot is None:
            raise RuntimeError(
                "SO101Driver is not connected — call connect() (or use the driver as a "
                "context manager) before commanding the arm."
            )
        return self._robot

    def _send(self, action: dict[str, float]) -> None:
        """Send a joint-target action and track it in the running joint dict."""
        robot = self._require_robot()
        try:
            robot.send_action(action)
        except Exception as exc:  # pragma: no cover - hardware path
            raise RuntimeError(f"SO101 send_action failed: {exc}") from exc
        self._joints.update(action)

    # -- ArmDriver interface -------------------------------------------------
    def connect(self) -> None:
        # TODO: verify the LeRobot import path against the installed version. As of the
        # researched API: `from lerobot.robots.so_follower import SO101Follower,
        # SO101FollowerConfig`. Older/newer layouts may use e.g.
        # `lerobot.common.robots.so101_follower`; adjust here if the import fails.
        try:
            from lerobot.robots.so_follower import (  # type: ignore
                SO101Follower,
                SO101FollowerConfig,
            )
        except Exception as exc:
            raise RuntimeError(
                "Could not import LeRobot's SO101Follower. Install lerobot and confirm the "
                "import path (tried lerobot.robots.so_follower). Original error: "
                f"{exc}"
            ) from exc

        cfg = SO101FollowerConfig(
            port=self.arm.port,
            id=self.arm.id,
            use_degrees=self.arm.use_degrees,
        )
        try:
            robot = SO101Follower(cfg)
            # calibrate=True prompts homing/range capture on the first run.
            robot.connect(calibrate=True)
        except Exception as exc:
            raise RuntimeError(
                f"Failed to connect to SO-101 on port {self.arm.port!r} "
                f"(id={self.arm.id!r}). Check the cable/port (`lerobot-find-port`) and "
                f"power. Original error: {exc}"
            ) from exc
        self._robot = robot

    def home(self) -> None:
        """Move to the ready pose: base at 0 deg, ball loaded, gripper closed."""
        self._joints = dict(self.arm.home_pose)
        self._send(self.arm.home_pose)
        self._yaw_bearing = self.arm.bearing_from_pan(
            self.arm.home_pose.get("shoulder_pan.pos", self.arm.pan_command(0.0))
        )
        self._is_aiming = False

    def aim(self, turn_to_deg: float) -> None:
        """Rotate only the base toward ``turn_to_deg``; other joints are preserved.

        Cheap enough to call every control cycle — it sends a single shoulder_pan target.
        """
        pan = self.arm.pan_command(turn_to_deg)
        self._send({"shoulder_pan.pos": pan})
        self._yaw_bearing = self.arm.bearing_from_pan(pan)
        self._is_aiming = True

    def throw(self, solution: InterceptSolution | None = None) -> None:
        """Stream the scripted throw keyframes, then return toward home.

        ``solution`` is accepted for interface parity but the scripted throw ignores it.
        Each keyframe is ``{"dt": hold_seconds, "joints": {motor: deg, ...}}``; the gripper
        release is already encoded at ``release_keyframe_index``. The running joint dict is
        seeded from the current pose so a keyframe need only specify the joints it changes.
        """
        self._require_robot()
        hz = self.arm.throw_command_hz
        dt_cmd = 1.0 / hz if hz and hz > 0 else None

        for kf in self.arm.throw_keyframes:
            hold = float(kf.get("dt", 0.0))
            target = dict(kf.get("joints", {}))
            if not target:
                # Nothing to change this step; just hold.
                if hold > 0:
                    time.sleep(hold)
                continue

            start = dict(self._joints)  # current targets before this keyframe
            # Optionally interpolate from current pose to the keyframe target at
            # throw_command_hz for a smoother motion; otherwise step + hold.
            steps = 1
            if dt_cmd is not None and hold > dt_cmd:
                steps = max(1, int(round(hold / dt_cmd)))

            if steps <= 1:
                self._send(target)
                if hold > 0:
                    time.sleep(hold)
                continue

            for i in range(1, steps + 1):
                frac = i / steps
                interp = {
                    motor: start.get(motor, val) + (val - start.get(motor, val)) * frac
                    for motor, val in target.items()
                }
                self._send(interp)
                time.sleep(hold / steps)

        self._last_throw_time = now()
        # Return toward the ready pose so we are reloaded for the next intercept.
        self.home()

    def get_state(self) -> ArmState:
        """Report measured joint angles and base yaw from the live observation."""
        robot = self._require_robot()
        try:
            obs = robot.get_observation()
        except Exception as exc:  # pragma: no cover - hardware path
            raise RuntimeError(f"SO101 get_observation failed: {exc}") from exc

        # Observation mixes '<motor>.pos' floats with camera arrays; keep only joint scalars.
        joints: dict[str, float] = {}
        for key, val in obs.items():
            if key.endswith(".pos"):
                try:
                    joints[key] = float(val)
                except (TypeError, ValueError):
                    continue

        pan = joints.get("shoulder_pan.pos")
        yaw = self.arm.bearing_from_pan(pan) if pan is not None else self._yaw_bearing
        return ArmState(
            base_yaw_deg=yaw,
            is_aiming=self._is_aiming,
            last_throw_time=self._last_throw_time,
            joints=joints,
        )

    def disconnect(self) -> None:
        if self._robot is not None:
            try:
                self._robot.disconnect()
            except Exception:  # pragma: no cover - best-effort teardown
                pass
            self._robot = None
        self._is_aiming = False
