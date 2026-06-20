"""Tests for boomber.advanced.kinematics — SO-101 FK/IK, catch pose, aim resolution.

Pure numpy; no optional deps. Deterministic (seeded RNG).
"""

from __future__ import annotations

import numpy as np
import pytest

from boomber.advanced import kinematics as kin
from boomber.advanced.contracts import ARM_MOTORS, AimCommand, IKSolution
from boomber.config import ArmConfig


def _is_arm_joint_dict(joints: dict) -> bool:
    return all(k in joints for k in ARM_MOTORS)


def test_import_is_safe():
    # Module must import without any heavy/optional deps.
    import importlib

    importlib.import_module("boomber.advanced.kinematics")


def test_fk_returns_arm_frame_vec3():
    geom = kin.SO101Geometry()
    home = {
        "shoulder_pan.pos": 0.0,
        "shoulder_lift.pos": 0.0,
        "elbow_flex.pos": 0.0,
        "wrist_flex.pos": 0.0,
        "wrist_roll.pos": 0.0,
    }
    p = kin.forward_kinematics(home, geom)
    assert p.shape == (3,)
    # All links horizontal forward: x = reach_max, y = 0, z = base_height.
    assert p[0] == pytest.approx(geom.reach_max_m, abs=1e-9)
    assert p[1] == pytest.approx(0.0, abs=1e-9)
    assert p[2] == pytest.approx(geom.base_height_m, abs=1e-9)


def test_fk_yaw_rotates_into_y():
    geom = kin.SO101Geometry()
    joints = {
        "shoulder_pan.pos": 90.0,
        "shoulder_lift.pos": 0.0,
        "elbow_flex.pos": 0.0,
        "wrist_flex.pos": 0.0,
        "wrist_roll.pos": 0.0,
    }
    p = kin.forward_kinematics(joints, geom)
    # Facing +90 deg -> along +y (left), x ~ 0.
    assert p[0] == pytest.approx(0.0, abs=1e-9)
    assert p[1] == pytest.approx(geom.reach_max_m, abs=1e-9)


def test_fk_lift_raises_ee():
    geom = kin.SO101Geometry()
    joints = {
        "shoulder_pan.pos": 0.0,
        "shoulder_lift.pos": 90.0,  # straight up
        "elbow_flex.pos": 0.0,
        "wrist_flex.pos": 0.0,
        "wrist_roll.pos": 0.0,
    }
    p = kin.forward_kinematics(joints, geom)
    assert p[2] == pytest.approx(geom.base_height_m + geom.reach_max_m, abs=1e-9)
    assert p[0] == pytest.approx(0.0, abs=1e-9)


def test_ik_then_fk_roundtrip_reachable_points():
    """FK(IK(p)) ~ p for points inside the workspace."""
    geom = kin.SO101Geometry()
    rng = np.random.default_rng(0)
    n_reachable = 0
    for _ in range(200):
        # Sample bearing, elevation, radius in a comfortable reachable band.
        bearing = rng.uniform(-80.0, 80.0)
        elev = rng.uniform(-30.0, 60.0)
        radius = rng.uniform(geom.reach_min_m + 0.02, geom.reach_max_m - 0.01)
        yaw = np.radians(bearing)
        e = np.radians(elev)
        horiz = radius * np.cos(e)
        target = np.array(
            [horiz * np.cos(yaw), horiz * np.sin(yaw),
             geom.base_height_m + radius * np.sin(e)],
            dtype=float,
        )
        sol = kin.inverse_kinematics(target, geom=geom)
        assert isinstance(sol, IKSolution)
        assert _is_arm_joint_dict(sol.joints)
        if sol.reachable:
            n_reachable += 1
            fk = kin.forward_kinematics(sol.joints, geom)
            assert np.linalg.norm(fk - target) < 1e-6
            assert sol.error < 1e-6
    # The sampling band should be mostly reachable.
    assert n_reachable > 150


def test_ik_pan_equals_bearing():
    geom = kin.SO101Geometry()
    target = np.array([0.15, 0.15, 0.10])  # bearing 45 deg
    sol = kin.inverse_kinematics(target, geom=geom)
    assert sol.joints["shoulder_pan.pos"] == pytest.approx(45.0, abs=1e-6)


def test_ik_unreachable_too_far_flagged():
    geom = kin.SO101Geometry()
    # Far beyond max reach.
    target = np.array([5.0, 0.0, geom.base_height_m])
    sol = kin.inverse_kinematics(target, geom=geom)
    assert sol.reachable is False
    assert sol.error > 0.0
    # Joints still returned (best clamped attempt), valid dict.
    assert _is_arm_joint_dict(sol.joints)
    # Best clamped reach points toward the target (bearing preserved).
    assert sol.joints["shoulder_pan.pos"] == pytest.approx(0.0, abs=1e-6)


def test_ik_unreachable_too_close_flagged():
    geom = kin.SO101Geometry()
    # Inside the inner workspace radius (very close to the pivot).
    target = np.array([geom.reach_min_m * 0.2, 0.0, geom.base_height_m])
    sol = kin.inverse_kinematics(target, geom=geom)
    assert sol.reachable is False


def test_ik_pan_limit_makes_unreachable():
    geom = kin.SO101Geometry()
    arm = ArmConfig()  # pan limits +/-100 deg
    # Bearing of 170 deg is beyond the +100 pan limit.
    bearing = np.radians(170.0)
    radius = 0.2
    target = np.array([radius * np.cos(bearing), radius * np.sin(bearing),
                       geom.base_height_m], dtype=float)
    sol = kin.inverse_kinematics(target, geom=geom, arm_cfg=arm)
    assert sol.reachable is False
    # Pan is clamped to the limit.
    assert sol.joints["shoulder_pan.pos"] == pytest.approx(arm.pan_max_deg, abs=1e-6)


def test_ik_respects_pan_sign_offset():
    geom = kin.SO101Geometry()
    arm = ArmConfig(pan_sign=-1.0, pan_zero_offset_deg=10.0)
    target = np.array([0.15, 0.15, 0.10])  # bearing 45 deg
    sol = kin.inverse_kinematics(target, geom=geom, arm_cfg=arm)
    # pan_command(45) = -1*45 + 10 = -35
    assert sol.joints["shoulder_pan.pos"] == pytest.approx(arm.pan_command(45.0), abs=1e-6)
    # FK uses raw pan angle; the realised bearing differs from target bearing here, but
    # within pan limits the IK should still flag reachable for the planar reach.
    assert sol.reachable is True


def test_yaw_elevation_ik_points_along_ray():
    geom = kin.SO101Geometry()
    reach = 0.25
    sol = kin.yaw_elevation_ik(30.0, 20.0, reach_m=reach, geom=geom)
    assert isinstance(sol, IKSolution)
    if sol.reachable:
        fk = kin.forward_kinematics(sol.joints, geom)
        # The EE should sit on the requested ray at ~reach distance from origin.
        assert np.linalg.norm(fk) == pytest.approx(reach, abs=1e-2)
        from boomber.geometry import bearing_deg, elevation_deg

        assert bearing_deg(fk) == pytest.approx(30.0, abs=1e-3)
        assert elevation_deg(fk) == pytest.approx(20.0, abs=1.0)


def test_catch_pose_opens_gripper():
    geom = kin.SO101Geometry()
    arm = ArmConfig()
    target = np.array([0.18, 0.05, 0.10])
    sol = kin.catch_pose(target, geom=geom, arm_cfg=arm)
    assert "gripper.pos" in sol.joints
    assert sol.joints["gripper.pos"] == pytest.approx(arm.gripper_open, abs=1e-9)
    # Arm joints still present.
    assert _is_arm_joint_dict(sol.joints)


def test_catch_pose_default_gripper_open():
    geom = kin.SO101Geometry()
    target = np.array([0.18, 0.0, 0.10])
    sol = kin.catch_pose(target, geom=geom, gripper_open=55.0)
    assert sol.joints["gripper.pos"] == pytest.approx(55.0, abs=1e-9)


def test_aim_command_joints_passthrough():
    joints = {
        "shoulder_pan.pos": 12.0,
        "shoulder_lift.pos": -5.0,
        "elbow_flex.pos": 30.0,
        "wrist_flex.pos": 0.0,
        "wrist_roll.pos": 0.0,
    }
    cmd = AimCommand(joints=joints, mode="joints")
    sol = kin.aim_command_to_joints(cmd)
    assert sol.reachable is True
    assert sol.error == pytest.approx(0.0)
    assert sol.joints == joints


def test_aim_command_yaw_elev_resolves():
    cmd = AimCommand(turn_to_deg=15.0, elevation_deg=10.0, mode="yaw_elev")
    sol = kin.aim_command_to_joints(cmd)
    assert isinstance(sol, IKSolution)
    assert sol.joints["shoulder_pan.pos"] == pytest.approx(15.0, abs=1e-6)


def test_aim_command_yaw_only_zero_elevation():
    cmd = AimCommand(turn_to_deg=-20.0, mode="yaw")
    sol = kin.aim_command_to_joints(cmd)
    assert sol.joints["shoulder_pan.pos"] == pytest.approx(-20.0, abs=1e-6)


def test_aim_command_bad_mode_raises():
    cmd = AimCommand(mode="nope")
    with pytest.raises(ValueError):
        kin.aim_command_to_joints(cmd)


def test_custom_geometry_link_lengths():
    geom = kin.SO101Geometry(
        base_height_m=0.10, l_shoulder_m=0.20, l_elbow_m=0.15, l_wrist_m=0.05
    )
    assert geom.reach_max_m == pytest.approx(0.40)
    target = np.array([0.25, 0.0, 0.15])
    sol = kin.inverse_kinematics(target, geom=geom)
    if sol.reachable:
        fk = kin.forward_kinematics(sol.joints, geom)
        assert np.linalg.norm(fk - target) < 1e-6
