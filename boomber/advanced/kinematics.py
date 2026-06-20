"""Approximate SO-101 forward / inverse kinematics for aim and catch poses.

Pure numpy (no optional deps). The SO-101 is treated as a base yaw (``shoulder_pan``)
plus a planar 2-link arm (``shoulder_lift`` + ``elbow_flex``) acting in the *vertical
plane* selected by the yaw, with ``wrist_flex`` used only to level the end-effector
(it does not move the EE position in this simplified model). All joints are the
``ARM_MOTORS`` keys in **degrees**; the gripper is ``0..100``.

Coordinate frame (see :mod:`boomber.types`): arm frame is x-forward / y-left / z-up,
metres, origin at the SO-101 base rotation axis. FK returns the end-effector point in
that arm frame; IK inverts it.

Joint-angle conventions (chosen so ``forward_kinematics`` and ``inverse_kinematics``
round-trip exactly for reachable targets):

* ``shoulder_pan`` — base yaw command (via :meth:`ArmConfig.pan_command`). The
  *physical* bearing it realises is recovered with :meth:`ArmConfig.bearing_from_pan`.
* ``shoulder_lift`` — angle of link 1 above the arm's horizontal plane (deg). ``0`` =
  link 1 points horizontally outward, ``+90`` = straight up.
* ``elbow_flex`` — angle of link 2 *relative to link 1* (deg). ``0`` = elbow straight
  (link 2 continues link 1), ``+`` bends the forearm upward.
* ``wrist_flex`` — orients the EE to point along the link-2 direction (level hint);
  position-neutral here.

These conventions are internal to this module's FK/IK pair and are not claimed to match
the raw STS3215 encoder zeros — calibrate ``SO101Geometry`` / ``ArmConfig`` offsets for a
physical arm. Link lengths default to rough SO-101 values and are configurable.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from boomber.advanced.contracts import (
    ARM_MOTORS,
    AimCommand,
    IKSolution,
    Vec3,
)
from boomber.config import ArmConfig


@dataclass
class SO101Geometry:
    """Approximate SO-101 link geometry (metres).

    ``base_height_m`` lifts the shoulder pivot above the arm-frame origin; the planar
    2-link reach is ``l_shoulder_m`` (upper arm) + ``l_elbow_m`` (forearm); ``l_wrist_m``
    is a short fixed extension to the gripper tip along the forearm direction. Defaults
    are rough real-arm values — tune for a calibrated arm.
    """

    base_height_m: float = 0.06
    l_shoulder_m: float = 0.12
    l_elbow_m: float = 0.12
    l_wrist_m: float = 0.06

    @property
    def reach_max_m(self) -> float:
        """Max distance from the shoulder pivot to the EE tip (arm fully extended)."""
        return self.l_shoulder_m + self.l_elbow_m + self.l_wrist_m

    @property
    def reach_min_m(self) -> float:
        """Min distance from the shoulder pivot to the EE tip (elbow folded back)."""
        return abs(self.l_shoulder_m - (self.l_elbow_m + self.l_wrist_m))


def _default_geom(geom: SO101Geometry | None) -> SO101Geometry:
    return geom if geom is not None else SO101Geometry()


def _joint(name: str, joints: dict[str, float], default: float = 0.0) -> float:
    """Read a ``"<motor>.pos"`` value in degrees, tolerating missing keys."""
    return float(joints.get(name, default))


# --------------------------------------------------------------------------------------
# Forward kinematics
# --------------------------------------------------------------------------------------
def forward_kinematics(
    joints: dict[str, float], geom: SO101Geometry | None = None
) -> Vec3:
    """End-effector arm-frame position from the SO-101 joint chain.

    Uses ``shoulder_pan`` (yaw) + ``shoulder_lift`` + ``elbow_flex`` + the wrist
    extension. ``wrist_flex`` only orients the tip and is folded into the forearm
    direction, so it does not change the position in this simplified model.
    """
    geom = _default_geom(geom)

    pan = np.radians(_joint("shoulder_pan.pos", joints))
    lift = np.radians(_joint("shoulder_lift.pos", joints))
    elbow = np.radians(_joint("elbow_flex.pos", joints))

    # Planar chain in the (horizontal-radius r, height z) plane of the yaw direction.
    a1 = lift                # link 1 angle above horizontal
    a2 = lift + elbow        # link 2 absolute angle (elbow is relative to link 1)
    a3 = a2                  # wrist extension continues the forearm direction

    r = (
        geom.l_shoulder_m * np.cos(a1)
        + geom.l_elbow_m * np.cos(a2)
        + geom.l_wrist_m * np.cos(a3)
    )
    z = (
        geom.base_height_m
        + geom.l_shoulder_m * np.sin(a1)
        + geom.l_elbow_m * np.sin(a2)
        + geom.l_wrist_m * np.sin(a3)
    )

    x = r * np.cos(pan)
    y = r * np.sin(pan)
    return np.array([x, y, z], dtype=float)


# --------------------------------------------------------------------------------------
# Inverse kinematics
# --------------------------------------------------------------------------------------
def _wrap_joints(
    pan_deg: float, lift_deg: float, elbow_deg: float, geom: SO101Geometry
) -> dict[str, float]:
    """Assemble an ARM_MOTORS joint dict.

    ``wrist_flex`` is left neutral (``0``): in this FK model the wrist extension
    continues the forearm direction, so the wrist angle does not change the EE position
    (it only re-orients the gripper, which the simplified model ignores). ``wrist_roll``
    is also neutral.
    """
    return {
        "shoulder_pan.pos": float(pan_deg),
        "shoulder_lift.pos": float(lift_deg),
        "elbow_flex.pos": float(elbow_deg),
        "wrist_flex.pos": 0.0,
        "wrist_roll.pos": 0.0,
    }


def _planar_ik(
    r: float, z_rel: float, geom: SO101Geometry
) -> tuple[float, float, bool]:
    """2-link IK in the (r, z_rel) plane to the end-effector tip.

    ``r`` is horizontal radius, ``z_rel`` is height above the shoulder pivot. Link 1 is
    ``l_shoulder_m``; link 2 is ``l_elbow_m + l_wrist_m`` because FK keeps the wrist
    extension collinear with the forearm. Returns (lift_deg, elbow_deg, reachable),
    "elbow-up" branch. On overreach/underreach returns the clamped best pose.
    """
    l1 = geom.l_shoulder_m
    l2 = geom.l_elbow_m + geom.l_wrist_m
    d = float(np.hypot(r, z_rel))

    reachable = True
    # Clamp the target distance into the annulus [|l1-l2|, l1+l2]; keep its direction so
    # the clamped pose still points at the target (best effort when out of workspace).
    d_clamped = d
    if d > l1 + l2:                      # too far: stretch toward target
        d_clamped = l1 + l2
        reachable = False
    elif d < abs(l1 - l2):               # too close: fold as far in as possible
        d_clamped = abs(l1 - l2)
        reachable = False
    scale = d_clamped / d if d > 1e-12 else 0.0
    rc = r * scale
    zc = z_rel * scale

    # Textbook 2-link planar IK (elbow-up). q2 is the *relative* elbow deflection so that
    # link2 absolute angle = a1 + q2, matching forward_kinematics.
    cos_q2 = (rc**2 + zc**2 - l1**2 - l2**2) / (2.0 * l1 * l2)
    cos_q2 = float(np.clip(cos_q2, -1.0, 1.0))
    q2 = float(np.arccos(cos_q2))                       # 0..pi (elbow-up)
    a1 = float(np.arctan2(zc, rc) - np.arctan2(l2 * np.sin(q2), l1 + l2 * np.cos(q2)))

    return float(np.degrees(a1)), float(np.degrees(q2)), reachable


def inverse_kinematics(
    target: Vec3,
    geom: SO101Geometry | None = None,
    arm_cfg: ArmConfig | None = None,
    seed: dict[str, float] | None = None,
) -> IKSolution:
    """IK to place the end-effector at an arm-frame ``target`` point.

    ``shoulder_pan`` = bearing (mapped through ``arm_cfg.pan_command`` and clamped to
    pan limits); ``shoulder_lift`` / ``elbow_flex`` solve the 2-link reach + elevation in
    the vertical plane; ``wrist_flex`` levels the tip. Returns ``reachable=False`` with the
    best clamped joints when the target is outside the workspace (or beyond pan limits);
    ``error`` is ``|FK(joints) - target|`` in metres.
    """
    geom = _default_geom(geom)
    _ = seed  # analytic solver is seed-independent; accepted for API parity
    target = np.asarray(target, float).reshape(3)
    tx, ty, tz = float(target[0]), float(target[1]), float(target[2])

    # --- base yaw -----------------------------------------------------------------
    bearing = float(np.degrees(np.arctan2(ty, tx)))
    pan_reachable = True
    if arm_cfg is not None:
        pan = arm_cfg.pan_command(bearing)               # already clamped to limits
        realised_bearing = arm_cfg.bearing_from_pan(pan)
        if abs(realised_bearing - bearing) > 1e-6:
            pan_reachable = False                        # bearing hit a pan limit
    else:
        pan = bearing
        realised_bearing = bearing

    # --- planar 2-link reach in the yaw plane -------------------------------------
    # FK keeps the wrist extension collinear with the forearm, so the planar IK solves
    # the (l_shoulder, l_elbow + l_wrist) 2-link chain straight to the EE tip.
    r = float(np.hypot(tx, ty))          # horizontal radius of the target
    z_rel = tz - geom.base_height_m      # height above the shoulder pivot

    lift_deg, elbow_deg, reach_ok = _planar_ik(r, z_rel, geom)
    joints = _wrap_joints(pan, lift_deg, elbow_deg, geom)

    reachable = bool(reach_ok and pan_reachable)
    fk = forward_kinematics(joints, geom)
    error = float(np.linalg.norm(fk - target))
    return IKSolution(joints=joints, reachable=reachable, error=error)


def yaw_elevation_ik(
    turn_to_deg: float,
    elevation_deg: float,
    reach_m: float = 0.30,
    geom: SO101Geometry | None = None,
    arm_cfg: ArmConfig | None = None,
) -> IKSolution:
    """Aim-only IK: point the end-effector along ``(turn_to, elevation)`` at ``reach_m``.

    Builds the arm-frame target point on the requested bearing/elevation ray and solves
    :func:`inverse_kinematics`. Used to resolve ``AimCommand`` mode ``"yaw_elev"``.
    """
    geom = _default_geom(geom)
    yaw = np.radians(turn_to_deg)
    elev = np.radians(elevation_deg)
    horiz = reach_m * np.cos(elev)
    target = np.array(
        [horiz * np.cos(yaw), horiz * np.sin(yaw), reach_m * np.sin(elev)],
        dtype=float,
    )
    return inverse_kinematics(target, geom=geom, arm_cfg=arm_cfg)


def catch_pose(
    target: Vec3,
    geom: SO101Geometry | None = None,
    arm_cfg: ArmConfig | None = None,
    gripper_open: float | None = None,
) -> IKSolution:
    """IK to place an OPEN gripper at ``target`` (catch / intercept pose).

    Solves :func:`inverse_kinematics` and appends ``gripper.pos`` set to the open value
    (``arm_cfg.gripper_open`` if available, else ``gripper_open``, else ``80.0``).
    """
    sol = inverse_kinematics(target, geom=geom, arm_cfg=arm_cfg)
    if gripper_open is not None:
        g = float(gripper_open)
    elif arm_cfg is not None:
        g = float(arm_cfg.gripper_open)
    else:
        g = 80.0
    joints = dict(sol.joints)
    joints["gripper.pos"] = g
    return IKSolution(joints=joints, reachable=sol.reachable, error=sol.error)


def aim_command_to_joints(
    cmd: AimCommand,
    geom: SO101Geometry | None = None,
    arm_cfg: ArmConfig | None = None,
) -> IKSolution:
    """Resolve an :class:`AimCommand` to an :class:`IKSolution`.

    * ``"joints"``   — passthrough of the explicit joints dict (reachable, error 0).
    * ``"yaw"``      — yaw-only: solve at a default reach with elevation 0.
    * ``"yaw_elev"`` — :func:`yaw_elevation_ik` at a default reach.
    """
    geom = _default_geom(geom)
    if cmd.mode == "joints":
        joints = dict(cmd.joints or {})
        return IKSolution(joints=joints, reachable=True, error=0.0)
    if cmd.mode == "yaw":
        return yaw_elevation_ik(
            cmd.turn_to_deg, 0.0, geom=geom, arm_cfg=arm_cfg
        )
    if cmd.mode == "yaw_elev":
        return yaw_elevation_ik(
            cmd.turn_to_deg, cmd.elevation_deg, geom=geom, arm_cfg=arm_cfg
        )
    raise ValueError(f"unknown AimCommand mode: {cmd.mode!r}")


__all__ = [
    "SO101Geometry",
    "forward_kinematics",
    "inverse_kinematics",
    "yaw_elevation_ik",
    "catch_pose",
    "aim_command_to_joints",
    "ARM_MOTORS",
]
