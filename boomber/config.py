"""Typed configuration loaded from the YAML files in ``config/``.

One :class:`AppConfig` bundles the three sub-configs. ``load_config()`` reads a directory
of YAML files (defaulting to ``./config``) and returns a fully-typed object so the rest of
the code never touches raw dicts.
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

import numpy as np
import yaml

DEFAULT_CONFIG_DIR = Path(__file__).resolve().parent.parent / "config"


def _filter_kwargs(cls: type, data: dict[str, Any]) -> dict[str, Any]:
    """Keep only keys that are real fields of ``cls`` (tolerates extra YAML keys)."""
    valid = {f.name for f in fields(cls)}
    return {k: v for k, v in (data or {}).items() if k in valid}


@dataclass
class CameraConfig:
    """iPhone camera intrinsics, source, and pose relative to the arm base."""

    # Video source: an RTSP URL, an OpenCV device index (as str), or "synthetic".
    source: str = "synthetic"
    width: int = 1280
    height: int = 720
    fps: int = 30

    # Pinhole intrinsics (pixels). Defaults are a rough 1280x720 guess; calibrate!
    fx: float = 1000.0
    fy: float = 1000.0
    cx: float = 640.0
    cy: float = 360.0

    # Known physical diameter of the tracked ball (metres) for known-size depth.
    ball_diameter_m: float = 0.04  # ~ping-pong ball

    # Extrinsics: camera pose in the arm frame.
    #   cam_translation_m: camera optical centre position in arm frame (x, y, z), metres.
    #   cam_euler_deg: rotation arm->camera as intrinsic XYZ Euler angles (roll, pitch, yaw)
    #                  in degrees. Identity means the camera's +z (optical axis) points
    #                  along the arm's +x (forward).
    cam_translation_m: list[float] = field(default_factory=lambda: [0.0, 0.5, 0.3])
    cam_euler_deg: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])

    # Detection
    yolo_model: str = "yolo11n.pt"
    target_classes: list[str] = field(default_factory=lambda: ["sports ball"])
    min_confidence: float = 0.35

    @property
    def K(self) -> np.ndarray:
        """3x3 camera intrinsic matrix."""
        return np.array(
            [[self.fx, 0.0, self.cx], [0.0, self.fy, self.cy], [0.0, 0.0, 1.0]],
            dtype=float,
        )


@dataclass
class ArmConfig:
    """SO-101 connection, base-yaw mapping, home pose, and the scripted throw."""

    port: str = "/dev/tty.usbmodem0000"  # find via `lerobot-find-port`
    id: str = "boomber_arm"
    use_degrees: bool = True

    # Map a desired arm-frame bearing (turn_to_deg) to the shoulder_pan motor command:
    #   shoulder_pan = pan_sign * turn_to_deg + pan_zero_offset_deg, clamped to limits.
    pan_zero_offset_deg: float = 0.0
    pan_sign: float = 1.0
    pan_min_deg: float = -100.0
    pan_max_deg: float = 100.0

    # Joint dict for the ready/home pose (degrees). gripper.pos is 0..100.
    home_pose: dict[str, float] = field(
        default_factory=lambda: {
            "shoulder_pan.pos": 0.0,
            "shoulder_lift.pos": -30.0,
            "elbow_flex.pos": 60.0,
            "wrist_flex.pos": 0.0,
            "wrist_roll.pos": 0.0,
            "gripper.pos": 20.0,  # closed enough to hold the ball
        }
    )

    gripper_open: float = 80.0
    gripper_closed: float = 15.0

    def pan_command(self, turn_to_deg: float) -> float:
        """Map an arm-frame bearing to the shoulder_pan motor angle, clamped to limits."""
        pan = self.pan_sign * turn_to_deg + self.pan_zero_offset_deg
        return float(min(self.pan_max_deg, max(self.pan_min_deg, pan)))

    def bearing_from_pan(self, pan_deg: float) -> float:
        """Inverse of :meth:`pan_command` (sign assumed non-zero)."""
        return float((pan_deg - self.pan_zero_offset_deg) / self.pan_sign)

    # The throw: a list of keyframes streamed in order. Each keyframe is
    #   {"dt": seconds_to_hold_before_next, "joints": {motor: deg, ...}}
    # The gripper is opened (release) at index ``release_keyframe_index``.
    throw_keyframes: list[dict] = field(
        default_factory=lambda: [
            {"dt": 0.20, "joints": {"shoulder_lift.pos": -60.0, "elbow_flex.pos": 110.0}},  # windup
            {"dt": 0.06, "joints": {"shoulder_lift.pos": 40.0, "elbow_flex.pos": -10.0}},  # swing
            {"dt": 0.04, "joints": {"gripper.pos": 80.0}},  # release
            {"dt": 0.20, "joints": {"shoulder_lift.pos": -30.0, "elbow_flex.pos": 60.0}},  # recover
        ]
    )
    release_keyframe_index: int = 2
    throw_command_hz: float = 80.0


@dataclass
class InterceptConfig:
    """Ballistics + intercept-search parameters."""

    gravity: float = 9.81  # m/s^2 (applied as -z in arm frame)
    # Projectile launch speed the arm can achieve (m/s). Set from throw calibration.
    # ~4 m/s is an optimistic-but-plausible vigorous flick of a light foam/ping-pong ball.
    launch_speed_mps: float = 4.0
    arm_reach_m: float = 0.45  # max horizontal distance the arm can plausibly hit
    arm_min_reach_m: float = 0.10
    # Intercept-time search window and resolution (seconds).
    t_min: float = 0.05
    t_max: float = 2.0
    t_step: float = 0.02
    # Account for the arm's own throw-to-release latency when scheduling the release.
    throw_latency_s: float = 0.15
    lead_enabled: bool = True


@dataclass
class AppConfig:
    camera: CameraConfig = field(default_factory=CameraConfig)
    arm: ArmConfig = field(default_factory=ArmConfig)
    intercept: InterceptConfig = field(default_factory=InterceptConfig)


def load_config(config_dir: str | Path | None = None) -> AppConfig:
    """Load ``camera.yaml``, ``arm.yaml``, ``intercept.yaml`` from ``config_dir``.

    Missing files or keys fall back to dataclass defaults, so this works out-of-the-box.
    """
    d = Path(config_dir) if config_dir else DEFAULT_CONFIG_DIR

    def _read(name: str) -> dict:
        p = d / name
        if not p.exists():
            return {}
        with open(p) as f:
            return yaml.safe_load(f) or {}

    return AppConfig(
        camera=CameraConfig(**_filter_kwargs(CameraConfig, _read("camera.yaml"))),
        arm=ArmConfig(**_filter_kwargs(ArmConfig, _read("arm.yaml"))),
        intercept=InterceptConfig(**_filter_kwargs(InterceptConfig, _read("intercept.yaml"))),
    )
