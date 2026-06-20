"""Shared v2 data contracts for the ``boomber.advanced`` subpackage.

These are the *only* cross-module interface for Phase-2 code: every advanced module imports
its inputs/outputs from here so 14 independent implementers cannot drift. We deliberately
reuse the stable core types (:class:`~boomber.types.TrackState`,
:class:`~boomber.types.Observation3D`, :class:`~boomber.types.Trajectory`,
:class:`~boomber.types.InterceptSolution`, :class:`~boomber.types.ArmState`) and only add
what the core lacks (multi-target tracking, stereo views, joint-space aim/IK, evaluation,
serializable session frames).

Dependency-light by construction: numpy + stdlib + :mod:`boomber.types` only. Import-safe —
no heavy/optional deps anywhere in this module.

Coordinate frames are unchanged from the core (see :mod:`boomber.types`): arm frame is
x-forward / y-left / z-up (metres); ``turn_to_deg`` is base yaw, ``0`` = forward, positive =
left. Joint dicts use the SO-101 LeRobot convention: keys ``"<motor>.pos"`` for
``shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll, gripper`` in degrees
(``gripper`` is 0..100).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any, Optional, Protocol, runtime_checkable

import numpy as np

from boomber.types import (
    ArmState,
    Detection,
    InterceptSolution,
    Observation3D,
    TrackState,
    Trajectory,
    Vec3,
    now,
)

__all__ = [
    # re-exported core types (so advanced modules import them from one place)
    "ArmState",
    "Detection",
    "InterceptSolution",
    "Observation3D",
    "TrackState",
    "Trajectory",
    "Vec3",
    "now",
    # multi-target tracking
    "TrackStatus",
    "Track",
    # stereo
    "CameraView",
    # aim / kinematics
    "AimCommand",
    "IKSolution",
    "JointWaypoint",
    "JointTrajectory",
    "SO101_MOTORS",
    "ARM_MOTORS",
    # evaluation
    "EvalMetrics",
    "EvalReport",
    # session record/replay
    "SessionFrame",
    # protocols
    "MultiTracker",
    "DepthBackend",
    "TelemetrySink",
]


# --------------------------------------------------------------------------------------
# SO-101 joint naming (single source of truth shared by kinematics / trajectory / safety)
# --------------------------------------------------------------------------------------
#: All SO-101 LeRobot motor keys (with the ``.pos`` suffix), in canonical order.
SO101_MOTORS: tuple[str, ...] = (
    "shoulder_pan.pos",
    "shoulder_lift.pos",
    "elbow_flex.pos",
    "wrist_flex.pos",
    "wrist_roll.pos",
    "gripper.pos",
)
#: The 5 positional arm joints (excludes the gripper), for FK/IK and trajectories.
ARM_MOTORS: tuple[str, ...] = SO101_MOTORS[:5]


# --------------------------------------------------------------------------------------
# Multi-target tracking
# --------------------------------------------------------------------------------------
class TrackStatus(str, Enum):
    """Lifecycle of a multi-target track."""

    TENTATIVE = "tentative"  # newly created, not yet confirmed by enough hits
    CONFIRMED = "confirmed"  # promoted: enough consecutive hits
    LOST = "lost"            # too many consecutive misses; pending deletion


@dataclass
class Track:
    """One tracked target managed by :class:`~boomber.advanced.multitrack.TrackManager`.

    Wraps a core :class:`~boomber.types.TrackState` with the bookkeeping a multi-object
    tracker needs (identity, lifecycle, hit/miss counters, age).
    """

    id: int
    state: TrackState
    status: TrackStatus = TrackStatus.TENTATIVE
    hits: int = 0            # total successful measurement associations
    misses: int = 0          # *consecutive* missed associations
    age: int = 0             # total update cycles since creation
    last_update: float = 0.0  # timestamp (seconds) of last associated measurement

    @property
    def position(self) -> Vec3:
        """Convenience: current arm-frame position from the wrapped state."""
        return self.state.position

    @property
    def is_alive(self) -> bool:
        """True while the track should still be considered (not LOST)."""
        return self.status is not TrackStatus.LOST


# --------------------------------------------------------------------------------------
# Stereo / multi-view geometry
# --------------------------------------------------------------------------------------
@dataclass
class CameraView:
    """A single calibrated view for stereo/multi-view triangulation.

    Mirrors the core extrinsic convention (:mod:`boomber.geometry`): ``R`` is the
    arm->camera rotation and ``C`` the camera centre in the arm frame, so
    ``p_cam = R @ (p_arm - C)``. ``K`` is the 3x3 pinhole intrinsic matrix.
    """

    K: np.ndarray            # (3,3) intrinsics
    R: np.ndarray            # (3,3) rotation arm->camera
    C: np.ndarray            # (3,) camera centre in arm frame
    name: str = "cam"

    @property
    def P(self) -> np.ndarray:
        """3x4 projection matrix mapping a homogeneous arm-frame point to pixels.

        ``x_pix ~ K @ [R | -R C] @ [p_arm; 1]``.
        """
        R = np.asarray(self.R, float)
        C = np.asarray(self.C, float)
        Rt = np.hstack([R, (-R @ C).reshape(3, 1)])
        return np.asarray(self.K, float) @ Rt


# --------------------------------------------------------------------------------------
# Aim / kinematics
# --------------------------------------------------------------------------------------
@dataclass
class AimCommand:
    """A unified aim request that can carry either a bearing/elevation or explicit joints.

    ``mode`` selects how a driver should interpret it:

    * ``"yaw"``       — rotate base to ``turn_to_deg`` only (core ``ArmDriver.aim`` parity).
    * ``"yaw_elev"``  — yaw plus an elevation hint (``elevation_deg``).
    * ``"joints"``    — drive the explicit ``joints`` dict (``"<motor>.pos"`` -> deg/0..100).
    """

    turn_to_deg: float = 0.0
    elevation_deg: float = 0.0
    joints: Optional[dict[str, float]] = None
    mode: str = "yaw"

    @classmethod
    def from_solution(cls, sol: InterceptSolution) -> "AimCommand":
        """Build a ``yaw_elev`` aim from an :class:`~boomber.types.InterceptSolution`."""
        return cls(
            turn_to_deg=sol.turn_to_deg,
            elevation_deg=sol.elevation_deg,
            mode="yaw_elev",
        )


@dataclass
class IKSolution:
    """Result of an inverse-kinematics solve for the SO-101 arm.

    ``joints`` maps ``"<motor>.pos"`` -> degrees (gripper 0..100) for the reachable pose;
    ``reachable`` is False when the target is outside the workspace (``joints`` then holds
    the best clamped attempt). ``error`` is the residual Euclidean distance (metres)
    between the FK of ``joints`` and the requested target point.
    """

    joints: dict[str, float]
    reachable: bool
    error: float = 0.0


@dataclass
class JointWaypoint:
    """One sampled point of a joint-space trajectory (arm joints only, degrees)."""

    t: float                       # time from trajectory start, seconds
    positions: dict[str, float]    # "<motor>.pos" -> deg
    velocities: Optional[dict[str, float]] = None  # deg/s, if available
    accelerations: Optional[dict[str, float]] = None  # deg/s^2, if available


@dataclass
class JointTrajectory:
    """A time-parameterised sequence of :class:`JointWaypoint` for streaming to the arm.

    Produced by :mod:`boomber.advanced.trajectory_gen` (min-jerk quintic). ``duration`` is
    the total time of the final waypoint; ``hz`` is the sampling rate it was generated at.
    """

    waypoints: list[JointWaypoint]
    duration: float
    hz: float = 50.0

    def at(self, t: float) -> JointWaypoint:
        """Return the waypoint nearest in time to ``t`` (clamped to the trajectory span)."""
        if not self.waypoints:
            raise ValueError("empty trajectory")
        ts = [w.t for w in self.waypoints]
        idx = int(np.clip(np.searchsorted(ts, t), 0, len(self.waypoints) - 1))
        return self.waypoints[idx]


# --------------------------------------------------------------------------------------
# Evaluation
# --------------------------------------------------------------------------------------
@dataclass
class EvalMetrics:
    """Aggregate metrics for a single evaluated scenario run.

    All errors are in metres / seconds. ``hit`` is the verdict (intercept within
    ``hit_radius_m`` of ground truth at the solved intercept time).
    """

    scenario: str = ""
    hit: bool = False
    feasible: bool = False
    threw: bool = False
    intercept_error_m: float = float("nan")   # |solved intercept - true target| at t_int
    aim_error_deg: float = float("nan")        # final bearing error vs. true target
    track_rmse_m: float = float("nan")         # RMS position error over the track
    detection_rate: float = float("nan")       # frames with a detection / total frames
    latency_ms: float = float("nan")           # mean per-frame compute latency
    n_frames: int = 0
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class EvalReport:
    """Collection of per-scenario :class:`EvalMetrics` plus computed aggregates."""

    metrics: list[EvalMetrics] = field(default_factory=list)
    config_name: str = ""

    @property
    def n(self) -> int:
        return len(self.metrics)

    @property
    def hit_rate(self) -> float:
        """Fraction of scenarios scored as a hit (0.0 if empty)."""
        return float(np.mean([m.hit for m in self.metrics])) if self.metrics else 0.0

    @property
    def feasible_rate(self) -> float:
        return float(np.mean([m.feasible for m in self.metrics])) if self.metrics else 0.0

    def summary(self) -> dict[str, Any]:
        """Flat dict of headline aggregates suitable for logging/printing/JSON."""
        def _meannan(key: str) -> float:
            vals = [getattr(m, key) for m in self.metrics]
            vals = [v for v in vals if v == v]  # drop NaNs
            return float(np.mean(vals)) if vals else float("nan")

        return {
            "config_name": self.config_name,
            "n": self.n,
            "hit_rate": self.hit_rate,
            "feasible_rate": self.feasible_rate,
            "mean_intercept_error_m": _meannan("intercept_error_m"),
            "mean_aim_error_deg": _meannan("aim_error_deg"),
            "mean_track_rmse_m": _meannan("track_rmse_m"),
            "mean_detection_rate": _meannan("detection_rate"),
            "mean_latency_ms": _meannan("latency_ms"),
        }


# --------------------------------------------------------------------------------------
# Session record / replay
# --------------------------------------------------------------------------------------
def _vec_to_list(v: Optional[np.ndarray]) -> Optional[list[float]]:
    return None if v is None else [float(x) for x in np.asarray(v, float).ravel()]


@dataclass
class SessionFrame:
    """A serializable snapshot of one pipeline cycle for recording/replay/telemetry.

    Holds the cycle's salient artefacts in JSON-friendly form. ``to_dict`` fully serializes
    (numpy arrays -> lists) so a session is a list of plain dicts; :meth:`from_dict`
    rebuilds the dataclass for replay. Frame images are intentionally *not* stored here
    (the recorder persists them separately) to keep sessions lightweight.
    """

    timestamp: float
    detection: Optional[Detection] = None
    state: Optional[TrackState] = None
    solution: Optional[InterceptSolution] = None
    threw: bool = False
    tracks: list[Track] = field(default_factory=list)  # multi-target snapshot (optional)

    def to_dict(self) -> dict[str, Any]:
        """Fully serialize to a JSON-safe dict (numpy arrays become lists)."""
        d: dict[str, Any] = {"timestamp": float(self.timestamp), "threw": bool(self.threw)}

        if self.detection is not None:
            d["detection"] = asdict(self.detection)
        else:
            d["detection"] = None

        if self.state is not None:
            d["state"] = {
                "position": _vec_to_list(self.state.position),
                "velocity": _vec_to_list(self.state.velocity),
                "acceleration": _vec_to_list(self.state.acceleration),
                "timestamp": float(self.state.timestamp),
                "covariance": (
                    None if self.state.covariance is None
                    else np.asarray(self.state.covariance, float).tolist()
                ),
            }
        else:
            d["state"] = None

        if self.solution is not None:
            s = self.solution
            d["solution"] = {
                "feasible": bool(s.feasible),
                "turn_to_deg": float(s.turn_to_deg),
                "elevation_deg": float(s.elevation_deg),
                "intercept_point": _vec_to_list(s.intercept_point),
                "intercept_time": (None if s.intercept_time is None else float(s.intercept_time)),
                "throw_time": (None if s.throw_time is None else float(s.throw_time)),
                "launch_speed": float(s.launch_speed),
                "reason": s.reason,
            }
        else:
            d["solution"] = None

        d["tracks"] = [
            {
                "id": t.id,
                "status": t.status.value,
                "hits": t.hits,
                "misses": t.misses,
                "age": t.age,
                "last_update": float(t.last_update),
                "position": _vec_to_list(t.state.position),
            }
            for t in self.tracks
        ]
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "SessionFrame":
        """Inverse of :meth:`to_dict` (tracks are restored as lightweight states)."""
        det = None
        if d.get("detection") is not None:
            det = Detection(**d["detection"])

        state = None
        if d.get("state") is not None:
            sd = d["state"]
            cov = sd.get("covariance")
            state = TrackState(
                position=np.asarray(sd["position"], float),
                velocity=np.asarray(sd["velocity"], float),
                acceleration=np.asarray(sd["acceleration"], float),
                timestamp=float(sd["timestamp"]),
                covariance=(None if cov is None else np.asarray(cov, float)),
            )

        sol = None
        if d.get("solution") is not None:
            sb = d["solution"]
            ip = sb.get("intercept_point")
            sol = InterceptSolution(
                feasible=bool(sb["feasible"]),
                turn_to_deg=float(sb["turn_to_deg"]),
                elevation_deg=float(sb["elevation_deg"]),
                intercept_point=(None if ip is None else np.asarray(ip, float)),
                intercept_time=sb.get("intercept_time"),
                throw_time=sb.get("throw_time"),
                launch_speed=float(sb.get("launch_speed", 0.0)),
                reason=sb.get("reason", ""),
            )

        tracks: list[Track] = []
        for td in d.get("tracks", []) or []:
            pos = np.asarray(td["position"], float)
            ts = float(td.get("last_update", d["timestamp"]))
            tstate = TrackState(
                position=pos,
                velocity=np.zeros(3),
                acceleration=np.zeros(3),
                timestamp=ts,
            )
            tracks.append(
                Track(
                    id=int(td["id"]),
                    state=tstate,
                    status=TrackStatus(td.get("status", "tentative")),
                    hits=int(td.get("hits", 0)),
                    misses=int(td.get("misses", 0)),
                    age=int(td.get("age", 0)),
                    last_update=ts,
                )
            )

        return cls(
            timestamp=float(d["timestamp"]),
            detection=det,
            state=state,
            solution=sol,
            threw=bool(d.get("threw", False)),
            tracks=tracks,
        )


# --------------------------------------------------------------------------------------
# Protocols (duck-typed seams; runtime-checkable, dependency-light)
# --------------------------------------------------------------------------------------
@runtime_checkable
class MultiTracker(Protocol):
    """Anything that maintains a set of :class:`Track` objects from observations."""

    def update(self, observations: list[Observation3D]) -> list[Track]:
        """Associate ``observations`` to tracks, run lifecycle, return live tracks."""
        ...

    @property
    def tracks(self) -> list[Track]:
        """Current live tracks (CONFIRMED + TENTATIVE)."""
        ...

    def reset(self) -> None: ...


@runtime_checkable
class DepthBackend(Protocol):
    """Anything that turns 2D detection(s) into an :class:`Observation3D`.

    The core :class:`~boomber.depth.DepthEstimator` already satisfies the single-camera
    case via ``locate``; stereo backends accept a per-view detection mapping.
    """

    def locate(self, det: Detection) -> Observation3D:
        ...


@runtime_checkable
class TelemetrySink(Protocol):
    """Anything that consumes :class:`SessionFrame` telemetry (dashboard, recorder, log)."""

    def publish(self, frame: SessionFrame) -> None:
        ...
