"""KiteML / LeRobot training + deploy wrappers and a synthetic bootstrap dataset.

This module is the bridge between Boomber's hardware-free "brain" and the KiteML cloud
training flow for the SO-101. It does two things:

1. **Thin subprocess wrappers** that *build* the ``lerobot-*`` command lists
   (``find_port`` / ``record`` / ``train`` / ``rollout`` / ``push_to_hub``) and can either
   return them (``dry_run``) or execute them. The command builders are pure stdlib and do
   not import ``lerobot`` / ``torch`` — so they're testable and import-safe — while
   :func:`run_cmd` shells out to the installed CLIs only when asked.

2. :func:`generate_synthetic_dataset`, which synthesises SO-101 *throw* episodes from the
   scripted ``ArmConfig.throw_keyframes`` (smoothed with the min-jerk trajectory generator
   and grounded by the kinematics model) and writes them in the on-disk **LeRobot dataset
   layout** (``meta/info.json``, ``meta/episodes.jsonl``, ``meta/tasks.jsonl``,
   ``meta/episodes_stats.jsonl``, ``data/chunk-000/episode_*.parquet`` or a JSONL fallback,
   and ``videos/`` placeholders). This gives KiteML *bootstrap* data to train a first
   policy before any human teleoperation episodes are recorded.

All heavy/optional deps (``lerobot``, ``torch``, ``pandas``/``pyarrow``) are imported
**lazily inside functions** so ``import boomber.advanced.kiteml`` never fails in the minimal
test env. Pure numpy/stdlib is used for the synthetic episode kinematics, and the dataset
writer degrades gracefully to a plain-JSONL fallback when LeRobot / parquet libs are absent.

----------------------------------------------------------------------------------------
INFERRED KiteML deploy flow (NOT fully publicly documented — verify before relying on it)
----------------------------------------------------------------------------------------
KiteML is a web IDE that trains LeRobot policies (ACT / SmolVLA / pi0) on a LeRobot dataset
using cloud GPUs. The CLI / MCP / deploy surface is **not** publicly documented, so the
steps below are *inferred* from the documented LeRobot CLIs and should be confirmed:

  1. Bootstrap data: ``generate_synthetic_dataset(repo_id, out_dir)`` here, OR record real
     teleop episodes with ``lerobot-record`` (see :func:`record_cmd`).
  2. Push the dataset to the Hugging Face Hub (KiteML reads HF repos):
     ``huggingface-cli upload <repo_id> <out_dir> --repo-type=dataset`` (or
     ``LeRobotDataset(...).push_to_hub()``; see :func:`push_to_hub_cmd`).
  3. In the KiteML web IDE: new project -> select the HF dataset repo -> choose policy type
     (ACT / SmolVLA / pi0) -> train on cloud GPU. Hackathon code ``ANTLER-PHYSICAL-AI1``
     grants a free Pro month. Support: 740-462-2212.
  4. Export / download the trained checkpoint from KiteML (export API not documented —
     INFERRED; the artifact is expected to be a standard LeRobot policy checkpoint dir).
  5. Deploy back onto the SO-101 via the documented LeRobot path:
     ``lerobot-rollout --policy.path=<ckpt> --robot.type=so101_follower --robot.port=<port>``
     (see :func:`rollout_cmd`), or via :class:`boomber.arm.policy_driver.PolicyDriver`.

Steps 2 (KiteML-specific upload), 4 (export) are flagged INFERRED throughout.
"""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import numpy as np

from boomber.advanced.contracts import ARM_MOTORS, SO101_MOTORS
from boomber.config import ArmConfig, load_config

__all__ = [
    "TrainConfig",
    "find_port_cmd",
    "record_cmd",
    "train_cmd",
    "rollout_cmd",
    "push_to_hub_cmd",
    "run_cmd",
    "kiteml_deploy_notes",
    "SO101_FOLLOWER_TYPE",
    "SO101_LEADER_TYPE",
    "generate_synthetic_dataset",
]

#: LeRobot ``--robot.type`` / ``--teleop.type`` identifiers for the SO-101.
SO101_FOLLOWER_TYPE = "so101_follower"
SO101_LEADER_TYPE = "so101_leader"

#: On-disk LeRobot dataset "codebase version" tag we write into ``meta/info.json``.
#: (LeRobot pins this in its dataset metadata; we target the v2.0 layout.)
_CODEBASE_VERSION = "v2.0"
#: LeRobot groups episodes into chunks of this many files on disk.
_DEFAULT_CHUNK_SIZE = 1000


# --------------------------------------------------------------------------------------
# Training config + subprocess command builders (pure stdlib; lerobot NOT imported)
# --------------------------------------------------------------------------------------
@dataclass
class TrainConfig:
    """Parameters for a KiteML/LeRobot training run (consumed by :func:`train_cmd`)."""

    repo_id: str
    policy_type: str = "act"  # 'act' | 'smolvla' | 'pi0'
    num_episodes: int = 30
    single_task: str = "Throw the ball at the target"
    output_dir: Optional[str] = None
    # Extra ``--key=value`` overrides forwarded verbatim to ``lerobot-train``.
    extra_args: dict[str, Any] = field(default_factory=dict)


def _flag(key: str, value: Any) -> str:
    """Render one ``--key=value`` LeRobot CLI flag (booleans -> true/false)."""
    if isinstance(value, bool):
        value = "true" if value else "false"
    return f"--{key}={value}"


def find_port_cmd() -> list[str]:
    """Command to discover the SO-101 serial port: ``['lerobot-find-port']``."""
    return ["lerobot-find-port"]


def record_cmd(
    repo_id: str,
    num_episodes: int,
    single_task: str,
    port: str,
    *,
    leader_port: str | None = None,
    fps: int = 30,
    robot_id: str = "boomber_arm",
    push_to_hub: bool = False,
    resume: bool = False,
) -> list[str]:
    """Build a ``lerobot-record`` teleoperation command (follower + leader).

    Records ``num_episodes`` of the ``single_task`` into the ``repo_id`` dataset, driving a
    follower SO-101 on ``port`` from a leader SO-101 on ``leader_port`` (defaults to
    ``port`` if not given). ``--dataset.push_to_hub`` controls Hub upload.
    """
    cmd = [
        "lerobot-record",
        _flag("robot.type", SO101_FOLLOWER_TYPE),
        _flag("robot.port", port),
        _flag("robot.id", robot_id),
        _flag("teleop.type", SO101_LEADER_TYPE),
        _flag("teleop.port", leader_port if leader_port is not None else port),
        _flag("dataset.repo_id", repo_id),
        _flag("dataset.num_episodes", int(num_episodes)),
        _flag("dataset.single_task", single_task),
        _flag("dataset.fps", int(fps)),
        _flag("dataset.push_to_hub", bool(push_to_hub)),
    ]
    if resume:
        cmd.append(_flag("resume", True))
    return cmd


def train_cmd(cfg: TrainConfig) -> list[str]:
    """Build a ``lerobot-train`` command from a :class:`TrainConfig`.

    Emits ``--policy.type`` and ``--dataset.repo_id`` (the two required selectors), an
    optional ``--output_dir``, and any ``cfg.extra_args`` as extra ``--key=value`` flags.
    """
    cmd = [
        "lerobot-train",
        _flag("policy.type", cfg.policy_type),
        _flag("dataset.repo_id", cfg.repo_id),
    ]
    if cfg.output_dir is not None:
        cmd.append(_flag("output_dir", cfg.output_dir))
    for key, value in cfg.extra_args.items():
        cmd.append(_flag(key, value))
    return cmd


def rollout_cmd(
    ckpt: str,
    port: str,
    *,
    robot_id: str = "boomber_arm",
    fps: int = 30,
    episodes: int | None = None,
) -> list[str]:
    """Build the documented deploy command: ``lerobot-rollout --policy.path=<ckpt> ...``.

    Runs a trained checkpoint on a physical SO-101 follower. This is the *documented*
    LeRobot deploy path (the KiteML export step that produces ``ckpt`` is INFERRED).
    """
    cmd = [
        "lerobot-rollout",
        _flag("policy.path", ckpt),
        _flag("robot.type", SO101_FOLLOWER_TYPE),
        _flag("robot.port", port),
        _flag("robot.id", robot_id),
        _flag("fps", int(fps)),
    ]
    if episodes is not None:
        cmd.append(_flag("episodes", int(episodes)))
    return cmd


def push_to_hub_cmd(repo_id: str, local_dir: str | Path) -> list[str]:
    """Build the (INFERRED) command to upload a local dataset folder to the HF Hub.

    KiteML reads datasets from the Hugging Face Hub; this uses ``huggingface-cli upload``
    with ``--repo-type=dataset``. The Python equivalent is ``LeRobotDataset.push_to_hub()``.
    """
    return [
        "huggingface-cli",
        "upload",
        repo_id,
        str(local_dir),
        "--repo-type=dataset",
    ]


def run_cmd(
    cmd: list[str],
    dry_run: bool = True,
    env: dict | None = None,
) -> "subprocess.CompletedProcess | list[str]":
    """Run (or just return) a built command.

    ``dry_run=True`` (the default — safe for tests and for the non-documented KiteML steps)
    returns the ``cmd`` list unchanged without executing anything. Otherwise the command is
    executed with :func:`subprocess.run` (``check=False``) and the
    :class:`subprocess.CompletedProcess` is returned. ``env`` is merged over the current
    process environment when provided.
    """
    if dry_run:
        return list(cmd)
    import os  # stdlib; local to keep the dry-run path import-free

    full_env = None
    if env is not None:
        full_env = {**os.environ, **{k: str(v) for k, v in env.items()}}
    return subprocess.run(cmd, env=full_env, check=False)


def kiteml_deploy_notes() -> str:
    """Return the inferred KiteML deploy steps (also documented in the module docstring)."""
    return (
        "KiteML deploy (INFERRED — CLI/MCP/export not publicly documented):\n"
        "  1. Bootstrap data: generate_synthetic_dataset() or lerobot-record (record_cmd).\n"
        "  2. Push dataset to HF Hub (push_to_hub_cmd / LeRobotDataset.push_to_hub).\n"
        "  3. KiteML web IDE: pick HF dataset repo, choose ACT/SmolVLA/pi0, train on GPU.\n"
        "     Hackathon code ANTLER-PHYSICAL-AI1 (free Pro month). Support 740-462-2212.\n"
        "  4. Export the trained checkpoint from KiteML (export API INFERRED).\n"
        "  5. Deploy: lerobot-rollout --policy.path=<ckpt> --robot.type=so101_follower\n"
        "     (rollout_cmd), or boomber.arm.policy_driver.PolicyDriver."
    )


# --------------------------------------------------------------------------------------
# Synthetic throw-episode kinematics (pure numpy; uses scripted keyframes + kinematics)
# --------------------------------------------------------------------------------------
def _keyframe_poses(arm: ArmConfig) -> list[dict[str, float]]:
    """Resolve the scripted ``throw_keyframes`` into a list of *full* joint poses.

    Each keyframe only specifies the joints it changes; we seed from ``home_pose`` and carry
    forward unchanged joints so every via-pose has all 6 ``SO101_MOTORS`` keys.
    """
    pose = {k: float(arm.home_pose.get(k, 0.0)) for k in SO101_MOTORS}
    poses = [dict(pose)]  # start at home
    for kf in arm.throw_keyframes:
        pose.update({k: float(v) for k, v in dict(kf.get("joints", {})).items()})
        poses.append(dict(pose))
    return poses


def _synthesize_episode_frames(
    arm: ArmConfig,
    base_yaw_deg: float,
    fps: int,
    jitter_std_deg: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, list[float]]:
    """Build one throw episode as smoothed per-frame joint states.

    Chains min-jerk segments through the scripted keyframe poses (offsetting the base yaw so
    different episodes aim at different bearings), samples at ``fps``, adds a touch of
    Gaussian jitter, and returns ``(state, action, timestamps)`` arrays where ``state`` is
    the 6-DoF observed joints and ``action`` is the commanded joints (action[i] ~ state[i+1]
    so a policy learns to predict the next pose — the standard LeRobot convention).
    """
    from boomber.advanced.trajectory_gen import multipoint_trajectory

    poses = _keyframe_poses(arm)
    # Offset the base yaw for this episode so the dataset spans a range of throw bearings.
    pan_cmd = arm.pan_command(base_yaw_deg)
    for p in poses:
        p["shoulder_pan.pos"] = pan_cmd

    # Segment durations from the keyframe ``dt`` holds (skip the synthetic home->kf0 lead-in
    # if it would be zero); guarantee strictly-positive durations for the trajectory gen.
    seg_dt = [max(0.04, float(kf.get("dt", 0.1))) for kf in arm.throw_keyframes]
    # multipoint needs n-1 segment durations for n via-poses.
    seg_dt = ([0.15] + seg_dt)[: len(poses) - 1]

    arm_poses = [{k: p[k] for k in ARM_MOTORS} for p in poses]
    traj = multipoint_trajectory(arm_poses, segment_durations=seg_dt, hz=float(fps))

    # Gripper schedule: hold the start gripper until the release keyframe, then open.
    grip_start = float(poses[0]["gripper.pos"])
    grip_open = float(arm.gripper_open)
    release_idx = int(getattr(arm, "release_keyframe_index", len(poses) - 1))
    # Map the release *keyframe* to its time along the chained trajectory.
    cum = np.concatenate([[0.0], np.cumsum(seg_dt)])
    release_t = float(cum[min(release_idx, len(cum) - 1)])

    states = []
    times = []
    for wp in traj.waypoints:
        row = [wp.positions[k] for k in ARM_MOTORS]
        grip = grip_open if wp.t >= release_t else grip_start
        row.append(grip)  # gripper.pos is the 6th SO101 motor
        if jitter_std_deg > 0.0:
            row = [v + float(rng.normal(0.0, jitter_std_deg)) for v in row]
        states.append(row)
        times.append(float(wp.t))

    state = np.asarray(states, dtype=np.float32)  # (N, 6)
    # Action = next observed state (last action repeats the final pose).
    action = np.vstack([state[1:], state[-1:]]).astype(np.float32)
    return state, action, times


# --------------------------------------------------------------------------------------
# LeRobot dataset writer
# --------------------------------------------------------------------------------------
def _dataset_features() -> dict[str, Any]:
    """LeRobot ``info.json`` feature schema for our 6-DoF joint state/action dataset."""
    motor_names = list(SO101_MOTORS)
    joint_feature = {
        "dtype": "float32",
        "shape": [len(motor_names)],
        "names": motor_names,
    }
    return {
        "observation.state": dict(joint_feature),
        "action": dict(joint_feature),
        "timestamp": {"dtype": "float32", "shape": [1], "names": None},
        "frame_index": {"dtype": "int64", "shape": [1], "names": None},
        "episode_index": {"dtype": "int64", "shape": [1], "names": None},
        "index": {"dtype": "int64", "shape": [1], "names": None},
        "task_index": {"dtype": "int64", "shape": [1], "names": None},
    }


def _write_parquet_or_jsonl(rows: list[dict[str, Any]], path: Path) -> Path:
    """Write episode frame ``rows`` as parquet if pandas is available, else as JSONL.

    Returns the actual path written (``.parquet`` or ``.jsonl``). Vector columns are kept as
    Python lists so both backends round-trip cleanly.
    """
    try:  # lazy: pandas/pyarrow are optional
        import pandas as pd  # type: ignore

        df = pd.DataFrame(rows)
        df.to_parquet(path)
        return path
    except Exception:
        # Fallback: a JSONL sidecar so the bootstrap data is still inspectable/usable.
        alt = path.with_suffix(".jsonl")
        with open(alt, "w") as f:
            for row in rows:
                f.write(json.dumps(row) + "\n")
        return alt


def _episode_rows(
    state: np.ndarray,
    action: np.ndarray,
    times: list[float],
    episode_index: int,
    global_start: int,
    task_index: int,
) -> list[dict[str, Any]]:
    """Build the per-frame row dicts for one episode (LeRobot frame schema)."""
    rows = []
    for i in range(state.shape[0]):
        rows.append(
            {
                "observation.state": state[i].tolist(),
                "action": action[i].tolist(),
                "timestamp": float(times[i]),
                "frame_index": int(i),
                "episode_index": int(episode_index),
                "index": int(global_start + i),
                "task_index": int(task_index),
            }
        )
    return rows


def generate_synthetic_dataset(
    repo_id: str,
    out_dir: str | Path,
    n_episodes: int = 5,
    fps: int = 30,
    seed: int = 0,
    *,
    arm_cfg: ArmConfig | None = None,
    single_task: str = "Throw the ball at the target",
    jitter_std_deg: float = 0.5,
    use_lerobot: bool = False,
) -> Path:
    """Synthesise SO-101 throw episodes and write them in the LeRobot dataset layout.

    Each episode is a smoothed (min-jerk) replay of the scripted ``ArmConfig.throw_keyframes``
    at a different base yaw, sampled at ``fps`` into 6-DoF ``observation.state`` / ``action``
    frames (degrees; gripper 0..100). The result is a self-contained dataset folder so KiteML
    has *bootstrap* data before any human teleoperation is recorded.

    Layout written under ``out_dir``::

        meta/info.json            # codebase version, fps, robot_type, features, totals
        meta/tasks.jsonl          # {task_index, task}
        meta/episodes.jsonl       # {episode_index, tasks, length}
        meta/episodes_stats.jsonl # {episode_index, stats:{feature:{min,max,mean,std,count}}}
        meta/stats.json           # dataset-wide per-feature stats
        data/chunk-000/episode_000000.parquet   # (or .jsonl fallback if pandas absent)
        videos/chunk-000/.gitkeep                # placeholder (no real frames synthesised)

    ``use_lerobot=True`` is reserved for building via the real ``LeRobotDataset`` API (lazy
    import). It is **not** required: by default this writes the folder with numpy/stdlib only,
    so it works in the minimal test env. When ``use_lerobot=True`` but ``lerobot`` is not
    installed, a clear :class:`RuntimeError` is raised (the only "forced" failure).

    Returns the path to the dataset root (``Path(out_dir)``).
    """
    out = Path(out_dir)
    if use_lerobot:
        try:  # lazy import only on the explicit opt-in path
            from lerobot.common.datasets.lerobot_dataset import LeRobotDataset  # type: ignore  # noqa: F401
        except Exception as exc:
            raise RuntimeError(
                "generate_synthetic_dataset(use_lerobot=True) needs the 'lerobot' package "
                "(and its dataset deps). Install lerobot, or omit use_lerobot to write the "
                "dataset folder with the built-in numpy/stdlib writer."
            ) from exc
        # NOTE: the real LeRobotDataset.create(...) + add_frame(...) flow would go here; the
        # numpy writer below produces an equivalent on-disk layout and is what tests use.

    arm = arm_cfg if arm_cfg is not None else load_config().arm
    rng = np.random.default_rng(seed)

    meta_dir = out / "meta"
    data_chunk = out / "data" / "chunk-000"
    video_chunk = out / "videos" / "chunk-000"
    for d in (meta_dir, data_chunk, video_chunk):
        d.mkdir(parents=True, exist_ok=True)

    # Spread episodes across a symmetric range of base yaws within the pan limits.
    yaw_lo = max(arm.pan_min_deg, -60.0) + 5.0
    yaw_hi = min(arm.pan_max_deg, 60.0) - 5.0
    if n_episodes <= 1:
        yaws = [0.0]
    else:
        yaws = list(np.linspace(yaw_lo, yaw_hi, int(n_episodes)))

    motor_names = list(SO101_MOTORS)
    episodes_meta: list[dict[str, Any]] = []
    episodes_stats: list[dict[str, Any]] = []
    global_index = 0
    total_frames = 0
    # Accumulate per-feature values for a dataset-wide stats.json.
    all_state: list[np.ndarray] = []
    all_action: list[np.ndarray] = []

    for ep in range(int(n_episodes)):
        state, action, times = _synthesize_episode_frames(
            arm, float(yaws[ep]), int(fps), float(jitter_std_deg), rng
        )
        rows = _episode_rows(
            state, action, times, episode_index=ep, global_start=global_index, task_index=0
        )
        ep_path = data_chunk / f"episode_{ep:06d}.parquet"
        _write_parquet_or_jsonl(rows, ep_path)

        n = state.shape[0]
        episodes_meta.append({"episode_index": ep, "tasks": [single_task], "length": int(n)})
        episodes_stats.append(
            {
                "episode_index": ep,
                "stats": {
                    "observation.state": _feature_stats(state),
                    "action": _feature_stats(action),
                },
            }
        )
        all_state.append(state)
        all_action.append(action)
        global_index += n
        total_frames += n

    # meta/tasks.jsonl
    _write_jsonl(meta_dir / "tasks.jsonl", [{"task_index": 0, "task": single_task}])
    # meta/episodes.jsonl
    _write_jsonl(meta_dir / "episodes.jsonl", episodes_meta)
    # meta/episodes_stats.jsonl
    _write_jsonl(meta_dir / "episodes_stats.jsonl", episodes_stats)

    # meta/stats.json (dataset-wide)
    stats = {
        "observation.state": _feature_stats(np.vstack(all_state)) if all_state else {},
        "action": _feature_stats(np.vstack(all_action)) if all_action else {},
    }
    with open(meta_dir / "stats.json", "w") as f:
        json.dump(stats, f, indent=2)

    # meta/info.json
    info = {
        "codebase_version": _CODEBASE_VERSION,
        "repo_id": repo_id,
        "robot_type": SO101_FOLLOWER_TYPE,
        "total_episodes": int(n_episodes),
        "total_frames": int(total_frames),
        "total_tasks": 1,
        "total_videos": 0,
        "total_chunks": 1,
        "chunks_size": _DEFAULT_CHUNK_SIZE,
        "fps": int(fps),
        "splits": {"train": f"0:{int(n_episodes)}"},
        "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
        "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
        "features": _dataset_features(),
        "motor_names": motor_names,
    }
    with open(meta_dir / "info.json", "w") as f:
        json.dump(info, f, indent=2)

    # videos/ placeholder so the directory exists in the layout even with no real frames.
    (video_chunk / ".gitkeep").write_text("")

    return out


def _feature_stats(arr: np.ndarray) -> dict[str, list[float] | int]:
    """Per-channel min/max/mean/std/count for a (N, D) feature array (LeRobot stats shape)."""
    a = np.asarray(arr, dtype=float)
    if a.ndim == 1:
        a = a.reshape(-1, 1)
    return {
        "min": a.min(axis=0).tolist(),
        "max": a.max(axis=0).tolist(),
        "mean": a.mean(axis=0).tolist(),
        "std": a.std(axis=0).tolist(),
        "count": int(a.shape[0]),
    }


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    """Write a list of dicts as a JSON-lines file."""
    with open(path, "w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
