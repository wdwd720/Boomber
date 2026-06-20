"""Tests for boomber.advanced.kiteml — command builders + synthetic LeRobot dataset.

These run with only numpy/stdlib installed: the command builders never import lerobot, and
the synthetic-dataset writer falls back to JSONL when pandas/pyarrow are absent. Heavy/optional
paths (use_lerobot=True) are guarded so the suite passes in the minimal env.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from boomber.advanced.contracts import SO101_MOTORS
from boomber.advanced.kiteml import (
    SO101_FOLLOWER_TYPE,
    SO101_LEADER_TYPE,
    TrainConfig,
    find_port_cmd,
    generate_synthetic_dataset,
    kiteml_deploy_notes,
    push_to_hub_cmd,
    record_cmd,
    rollout_cmd,
    run_cmd,
    train_cmd,
)
from boomber.config import ArmConfig


def test_import_is_safe():
    # Module must import without any heavy/optional deps present.
    import boomber.advanced.kiteml as km  # noqa: F401


# --------------------------------------------------------------------------------------
# Command builders
# --------------------------------------------------------------------------------------
def test_find_port_cmd():
    assert find_port_cmd() == ["lerobot-find-port"]


def test_record_cmd_argv():
    cmd = record_cmd(
        repo_id="user/boomber_throws",
        num_episodes=30,
        single_task="Throw the ball at the target",
        port="/dev/ttyACM0",
    )
    assert cmd[0] == "lerobot-record"
    assert f"--robot.type={SO101_FOLLOWER_TYPE}" in cmd
    assert f"--teleop.type={SO101_LEADER_TYPE}" in cmd
    assert "--robot.port=/dev/ttyACM0" in cmd
    # Leader port defaults to the follower port when not supplied.
    assert "--teleop.port=/dev/ttyACM0" in cmd
    assert "--dataset.repo_id=user/boomber_throws" in cmd
    assert "--dataset.num_episodes=30" in cmd
    assert "--dataset.single_task=Throw the ball at the target" in cmd
    # push_to_hub default is false (boolean rendered lowercase).
    assert "--dataset.push_to_hub=false" in cmd


def test_record_cmd_distinct_leader_port_and_push():
    cmd = record_cmd(
        repo_id="u/r",
        num_episodes=5,
        single_task="t",
        port="/dev/follower",
        leader_port="/dev/leader",
        push_to_hub=True,
        resume=True,
    )
    assert "--robot.port=/dev/follower" in cmd
    assert "--teleop.port=/dev/leader" in cmd
    assert "--dataset.push_to_hub=true" in cmd
    assert "--resume=true" in cmd


def test_train_cmd_argv():
    cfg = TrainConfig(
        repo_id="user/boomber_throws",
        policy_type="act",
        output_dir="/tmp/ckpt",
        extra_args={"steps": 20000, "batch_size": 8},
    )
    cmd = train_cmd(cfg)
    assert cmd[0] == "lerobot-train"
    assert "--policy.type=act" in cmd
    assert "--dataset.repo_id=user/boomber_throws" in cmd
    assert "--output_dir=/tmp/ckpt" in cmd
    assert "--steps=20000" in cmd
    assert "--batch_size=8" in cmd


def test_train_cmd_omits_output_dir_when_none():
    cmd = train_cmd(TrainConfig(repo_id="u/r", policy_type="smolvla"))
    assert "--policy.type=smolvla" in cmd
    assert not any(c.startswith("--output_dir=") for c in cmd)


def test_rollout_cmd_argv():
    cmd = rollout_cmd("/tmp/ckpt", port="/dev/ttyACM0", episodes=3)
    assert cmd[0] == "lerobot-rollout"
    assert "--policy.path=/tmp/ckpt" in cmd
    assert f"--robot.type={SO101_FOLLOWER_TYPE}" in cmd
    assert "--robot.port=/dev/ttyACM0" in cmd
    assert "--episodes=3" in cmd


def test_push_to_hub_cmd_argv():
    cmd = push_to_hub_cmd("user/boomber_throws", "/data/ds")
    assert cmd[0] == "huggingface-cli"
    assert "upload" in cmd
    assert "user/boomber_throws" in cmd
    assert "/data/ds" in cmd
    assert "--repo-type=dataset" in cmd


def test_run_cmd_dry_run_returns_cmd_without_executing():
    cmd = find_port_cmd()
    out = run_cmd(cmd, dry_run=True)
    assert out == cmd
    assert out is not cmd  # returns a copy, not the same list object


def test_run_cmd_executes_when_not_dry_run():
    # A harmless real command so we exercise the subprocess path deterministically.
    import subprocess

    res = run_cmd(["true"], dry_run=False)
    assert isinstance(res, subprocess.CompletedProcess)
    assert res.returncode == 0


def test_kiteml_deploy_notes_mentions_inferred_and_contacts():
    notes = kiteml_deploy_notes()
    assert "INFERRED" in notes
    assert "ANTLER-PHYSICAL-AI1" in notes
    assert "740-462-2212" in notes
    assert "lerobot-rollout" in notes


# --------------------------------------------------------------------------------------
# Synthetic dataset writer
# --------------------------------------------------------------------------------------
def _read_jsonl(path: Path) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def test_generate_synthetic_dataset_folder_structure(tmp_path):
    out = generate_synthetic_dataset(
        repo_id="user/boomber_throws",
        out_dir=tmp_path / "ds",
        n_episodes=3,
        fps=30,
        seed=0,
    )
    out = Path(out)
    assert out.is_dir()

    # meta files exist.
    meta = out / "meta"
    for name in ("info.json", "tasks.jsonl", "episodes.jsonl", "episodes_stats.jsonl", "stats.json"):
        assert (meta / name).is_file(), name

    # data chunk dir with one frame file per episode.
    data_dir = out / "data" / "chunk-000"
    assert data_dir.is_dir()
    files = sorted(data_dir.glob("episode_*"))
    assert len(files) == 3
    # File is either parquet (pandas present) or a jsonl fallback.
    assert all(f.suffix in (".parquet", ".jsonl") for f in files)

    # videos placeholder dir exists.
    assert (out / "videos" / "chunk-000").is_dir()


def test_generate_synthetic_dataset_info_json_contents(tmp_path):
    out = Path(
        generate_synthetic_dataset("u/r", tmp_path / "ds", n_episodes=4, fps=25, seed=1)
    )
    info = json.loads((out / "meta" / "info.json").read_text())
    assert info["robot_type"] == SO101_FOLLOWER_TYPE
    assert info["fps"] == 25
    assert info["total_episodes"] == 4
    assert info["total_frames"] > 0
    assert info["repo_id"] == "u/r"
    # Feature schema describes the 6-DoF joint state/action with motor names.
    feats = info["features"]
    assert feats["observation.state"]["shape"] == [len(SO101_MOTORS)]
    assert feats["observation.state"]["names"] == list(SO101_MOTORS)
    assert feats["action"]["shape"] == [len(SO101_MOTORS)]


def test_generate_synthetic_dataset_episodes_metadata(tmp_path):
    out = Path(generate_synthetic_dataset("u/r", tmp_path / "ds", n_episodes=2, seed=2))
    eps = _read_jsonl(out / "meta" / "episodes.jsonl")
    assert len(eps) == 2
    assert [e["episode_index"] for e in eps] == [0, 1]
    assert all(e["length"] > 0 for e in eps)
    assert all(e["tasks"] for e in eps)

    tasks = _read_jsonl(out / "meta" / "tasks.jsonl")
    assert tasks == [{"task_index": 0, "task": "Throw the ball at the target"}]

    # total_frames in info must equal the sum of per-episode lengths.
    info = json.loads((out / "meta" / "info.json").read_text())
    assert info["total_frames"] == sum(e["length"] for e in eps)


def test_generate_synthetic_dataset_frame_rows_have_full_joint_vectors(tmp_path):
    out = Path(generate_synthetic_dataset("u/r", tmp_path / "ds", n_episodes=1, seed=3))
    files = sorted((out / "data" / "chunk-000").glob("episode_*"))
    assert len(files) == 1
    f = files[0]

    if f.suffix == ".jsonl":
        rows = _read_jsonl(f)
    else:  # pragma: no cover - only when pandas is installed
        pd = pytest.importorskip("pandas")
        rows = pd.read_parquet(f).to_dict("records")

    assert len(rows) > 0
    row = rows[0]
    # 6-DoF state + action vectors and the bookkeeping columns.
    assert len(row["observation.state"]) == len(SO101_MOTORS)
    assert len(row["action"]) == len(SO101_MOTORS)
    assert row["episode_index"] == 0
    assert row["frame_index"] == 0
    assert "timestamp" in row and "index" in row and "task_index" in row


def test_generate_synthetic_dataset_is_deterministic(tmp_path):
    a = Path(generate_synthetic_dataset("u/r", tmp_path / "a", n_episodes=2, seed=7))
    b = Path(generate_synthetic_dataset("u/r", tmp_path / "b", n_episodes=2, seed=7))
    stats_a = json.loads((a / "meta" / "stats.json").read_text())
    stats_b = json.loads((b / "meta" / "stats.json").read_text())
    assert stats_a == stats_b


def test_generate_synthetic_dataset_single_episode(tmp_path):
    # n_episodes=1 hits the special-cased single-yaw branch.
    out = Path(generate_synthetic_dataset("u/r", tmp_path / "ds", n_episodes=1, seed=0))
    info = json.loads((out / "meta" / "info.json").read_text())
    assert info["total_episodes"] == 1
    assert len(list((out / "data" / "chunk-000").glob("episode_*"))) == 1


def test_generate_synthetic_dataset_respects_arm_cfg(tmp_path):
    # A custom ArmConfig with a tight gripper-open value should appear in episode states:
    # the final (post-release) frame's gripper must equal gripper_open within jitter.
    arm = ArmConfig(gripper_open=95.0)
    out = Path(
        generate_synthetic_dataset(
            "u/r",
            tmp_path / "ds",
            n_episodes=1,
            seed=0,
            arm_cfg=arm,
            jitter_std_deg=0.0,  # disable jitter for an exact check
        )
    )
    f = sorted((out / "data" / "chunk-000").glob("episode_*"))[0]
    if f.suffix == ".jsonl":
        rows = _read_jsonl(f)
    else:  # pragma: no cover
        pd = pytest.importorskip("pandas")
        rows = pd.read_parquet(f).to_dict("records")
    grip_idx = list(SO101_MOTORS).index("gripper.pos")
    last_grip = rows[-1]["observation.state"][grip_idx]
    assert last_grip == pytest.approx(95.0, abs=1e-3)


def test_generate_synthetic_dataset_use_lerobot_raises_without_dep(tmp_path):
    # Forcing the lerobot path without lerobot installed must raise a clear error.
    pytest.importorskip
    try:
        import lerobot  # noqa: F401

        installed = True
    except Exception:
        installed = False

    if installed:  # pragma: no cover - lerobot not installed in the test env
        pytest.skip("lerobot is installed; the forced-failure path is not exercised")
    with pytest.raises(RuntimeError, match="lerobot"):
        generate_synthetic_dataset("u/r", tmp_path / "ds", n_episodes=1, use_lerobot=True)
