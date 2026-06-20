"""Learned throw executor — drives the SO-101 with a KiteML/LeRobot-trained policy.

Same :class:`~boomber.arm.driver.ArmDriver` seam as the scripted
:class:`~boomber.arm.so101_driver.SO101Driver`, but the *throw* is delegated to a trained
policy (e.g. SmolVLA / ACT) instead of replaying keyframes. ``aim``/``home`` still command
the ``shoulder_pan`` base yaw directly (the policy owns the launch motion); ``throw`` runs a
short closed-loop rollout: observe -> ``policy.select_action`` -> ``send_action``, paced at
``throw_command_hz`` for a bounded number of steps, then returns home.

All heavy/optional deps (``lerobot``, ``torch``) are imported lazily in :meth:`connect`, so
``import boomber.arm.policy_driver`` stays cheap and never fails on a machine without them.
"""

from __future__ import annotations

import time

from boomber.arm.driver import ArmDriver
from boomber.config import ArmConfig
from boomber.types import ArmState, InterceptSolution, now


class PolicyDriver(ArmDriver):
    """Run a LeRobot policy checkpoint as the SO-101 throw controller."""

    name = "policy"

    # How long (seconds) the closed-loop throw rollout may run before bailing to home.
    max_throw_duration_s: float = 3.0

    def __init__(self, arm: ArmConfig, policy_path: str | None):
        self.arm = arm
        self.policy_path = policy_path
        self._robot = None  # lerobot SO101Follower, set in connect()
        self._policy = None  # loaded lerobot policy, set in connect()
        self._pan_cmd = self.arm.pan_command(0.0)
        self._yaw_bearing = 0.0
        self._last_throw_time: float | None = None
        self._connected = False

    # -- ArmDriver interface -------------------------------------------------
    def connect(self) -> None:
        """Open the SO-101 connection and load the policy checkpoint.

        Mirrors :class:`SO101Driver.connect` for the robot, then loads the policy from
        ``policy_path`` (a local checkpoint dir or an HF repo id). Raises if no path is set.
        """
        if self.policy_path is None:
            raise ValueError(
                "PolicyDriver requires policy_path (a local LeRobot checkpoint dir or an "
                "HF repo id). Pass --policy-path / set it in the constructor."
            )

        # Lazy imports: keep module import-safe when lerobot/torch aren't installed.
        try:
            from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
        except Exception as exc:  # pragma: no cover - depends on optional dep
            raise RuntimeError(
                "lerobot is required for PolicyDriver. Install it (and torch) to run the "
                "policy on real hardware."
            ) from exc

        self._robot = SO101Follower(
            SO101FollowerConfig(
                port=self.arm.port,
                id=self.arm.id,
                use_degrees=self.arm.use_degrees,
            )
        )
        # First run prompts homing/range calibration via the LeRobot CLI flow.
        self._robot.connect(calibrate=True)
        self._policy = self._load_policy(self.policy_path)
        self._connected = True

    def home(self) -> None:
        """Move to the ready/home pose and zero the base yaw."""
        self.aim(0.0)
        self._send_joint_targets(self.arm.home_pose)

    def aim(self, turn_to_deg: float) -> None:
        """Command the base yaw (``shoulder_pan``) toward ``turn_to_deg``, clamped."""
        self._pan_cmd = self.arm.pan_command(turn_to_deg)
        self._yaw_bearing = self.arm.bearing_from_pan(self._pan_cmd)
        self._send_joint_targets({"shoulder_pan.pos": self._pan_cmd})

    def throw(self, solution: InterceptSolution | None = None) -> None:
        """Run a short closed-loop policy rollout to execute the throw, then return home.

        ``solution`` is accepted for interface parity; the trained policy infers the launch
        motion from its observations. We pace commands at ``throw_command_hz`` and cap the
        rollout by both a step budget and a wall-clock budget so a misbehaving policy can't
        run away.
        """
        if self._robot is None or self._policy is None:
            raise RuntimeError("PolicyDriver.connect() must be called before throw().")

        hz = max(1.0, float(self.arm.throw_command_hz))
        period = 1.0 / hz
        max_steps = max(1, int(self.max_throw_duration_s * hz))
        deadline = now() + self.max_throw_duration_s

        for _ in range(max_steps):
            step_start = now()
            obs = self._robot.get_observation()
            action = self._policy.select_action(obs)
            self._robot.send_action(action)

            if now() >= deadline:
                break
            # Pace to the command rate, accounting for time spent inferring/sending.
            sleep_s = period - (now() - step_start)
            if sleep_s > 0:
                time.sleep(sleep_s)

        self._last_throw_time = now()
        # Settle back to a known, safe pose after the learned motion.
        self.home()

    def get_state(self) -> ArmState:
        """Return the current reported arm state (joints from the live observation)."""
        joints: dict[str, float] = {"shoulder_pan.pos": self._pan_cmd}
        if self._robot is not None:
            try:
                obs = self._robot.get_observation()
                joints = {k: float(v) for k, v in obs.items() if k.endswith(".pos")}
            except Exception:
                pass  # fall back to last commanded pan if the robot can't be read
        return ArmState(
            base_yaw_deg=self._yaw_bearing,
            is_aiming=self._connected,
            last_throw_time=self._last_throw_time,
            joints=joints,
        )

    def disconnect(self) -> None:
        """Release the SO-101 connection."""
        if self._robot is not None:
            try:
                self._robot.disconnect()
            except Exception:
                pass
        self._robot = None
        self._policy = None
        self._connected = False

    # -- helpers -------------------------------------------------------------
    def _send_joint_targets(self, joints: dict[str, float]) -> None:
        """Send a partial joint-target action to the robot (degrees; gripper.pos 0..100)."""
        if self._robot is None:
            raise RuntimeError("PolicyDriver.connect() must be called before commanding.")
        self._robot.send_action({k: float(v) for k, v in joints.items()})

    def _load_policy(self, policy_path: str):
        """Load a trained LeRobot policy from a checkpoint dir or HF repo id.

        Reference deploy path (the documented way to run a checkpoint on the SO-101)::

            lerobot-rollout --policy.path=<ckpt> \\
                --robot.type=so101_follower --robot.port=<port>

        The exact KiteML export + LeRobot policy-load Python API is not publicly documented,
        so this isolates the uncertain step. We try ``lerobot``'s policy factory / pretrained
        loader; if the available API differs, this raises a clear error pointing at the
        ``lerobot-rollout`` reference above.

        TODO(kiteml): confirm the policy-load API for the exported checkpoint. Likely one of:
          * ``from lerobot.policies.factory import make_policy`` then load weights, or
          * ``<PolicyClass>.from_pretrained(policy_path)`` (e.g. SmolVLAPolicy/ACTPolicy).
        The returned object must expose ``select_action(observation) -> {'<motor>.pos': deg}``.
        """
        # Preferred: a policy class with HF-style ``from_pretrained`` (ACT / SmolVLA / pi0).
        try:
            from lerobot.policies.factory import get_policy_class  # type: ignore

            # Without the checkpoint's config we can't know the policy type up front; the
            # pretrained loaders below are the robust path. Kept here as a documented hook.
            _ = get_policy_class  # noqa: F841
        except Exception:
            pass

        last_exc: Exception | None = None
        for module_path, class_name in (
            ("lerobot.policies.smolvla.modeling_smolvla", "SmolVLAPolicy"),
            ("lerobot.policies.act.modeling_act", "ACTPolicy"),
            ("lerobot.policies.pi0.modeling_pi0", "PI0Policy"),
        ):
            try:
                module = __import__(module_path, fromlist=[class_name])
                policy_cls = getattr(module, class_name)
                policy = policy_cls.from_pretrained(policy_path)
                # Put the policy in eval/inference mode if it's a torch module.
                try:
                    import torch  # noqa: F401

                    if hasattr(policy, "eval"):
                        policy.eval()
                except Exception:
                    pass
                return policy
            except Exception as exc:  # try the next candidate policy class
                last_exc = exc
                continue

        raise NotImplementedError(
            "Could not load a LeRobot policy from "
            f"{policy_path!r}. The KiteML export + LeRobot policy-load Python API is not "
            "publicly documented; verify the policy class / loader for your checkpoint. The "
            "documented deploy path is:\n"
            "  lerobot-rollout --policy.path=<ckpt> --robot.type=so101_follower "
            "--robot.port=<port>\n"
            "Adjust PolicyDriver._load_policy to match the available lerobot API. The "
            "loaded object must expose select_action(obs) -> {'<motor>.pos': deg}."
        ) from last_exc
