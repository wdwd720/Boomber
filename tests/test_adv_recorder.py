"""Tests for boomber.advanced.recorder (SessionRecorder / SessionReplayer).

Deterministic, hardware-free, seeded. Uses only installed deps (numpy + stdlib). Verifies:
import safety, the TelemetrySink protocol, JSONL+CSV writing, the PipelineResult adapter,
the optional ``.npz`` image sidecar, and — the headline requirement — that recording N
frames then replaying reproduces the exact detections and timestamps, including driving the
core TargetingPipeline through the replay FrameSource+Detector adapters.
"""

from __future__ import annotations

import csv
import importlib
import json

import numpy as np
import pytest

from boomber.advanced.contracts import SessionFrame, TelemetrySink
from boomber.advanced.recorder import SessionRecorder, SessionReplayer
from boomber.interfaces import Detector, FrameSource
from boomber.types import Detection, InterceptSolution, Observation3D, TrackState


# --------------------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------------------
def _detection(ts: float, u: float = 320.0, v: float = 240.0) -> Detection:
    return Detection(
        u=u, v=v, width=40.0, height=42.0, confidence=0.91,
        timestamp=ts, track_id=1, class_name="ball",
    )


def _state(ts: float, p) -> TrackState:
    return TrackState(
        position=np.asarray(p, float),
        velocity=np.array([0.1, 0.2, -0.3]),
        acceleration=np.array([0.0, 0.0, -9.81]),
        timestamp=ts,
        covariance=np.eye(9) * 0.01,
    )


def _solution(turn: float = 12.0) -> InterceptSolution:
    return InterceptSolution(
        feasible=True, turn_to_deg=turn, elevation_deg=8.0,
        intercept_point=np.array([0.3, 0.1, 0.4]),
        intercept_time=0.5, throw_time=0.2, launch_speed=3.0, reason="",
    )


def _make_frames(n: int = 6, fps: float = 30.0) -> list[SessionFrame]:
    """A deterministic session: some frames have detections, some don't.

    Exactly one (the last non-dropout) frame carries ``threw=True``.
    """
    dt = 1.0 / fps
    # Index of the last frame that is not a dropout (i % 3 != 2).
    throw_idx = max(i for i in range(n) if i % 3 != 2)
    frames: list[SessionFrame] = []
    for i in range(n):
        ts = i * dt
        if i % 3 == 2:  # every third frame: a dropout (no detection / state)
            frames.append(SessionFrame(timestamp=ts, detection=None, threw=False))
        else:
            frames.append(
                SessionFrame(
                    timestamp=ts,
                    detection=_detection(ts, u=300.0 + i, v=200.0 + 2 * i),
                    state=_state(ts, [0.2 + 0.01 * i, 0.0, 0.5]),
                    solution=_solution(turn=float(i)),
                    threw=(i == throw_idx),
                )
            )
    return frames


# --------------------------------------------------------------------------------------
# import safety + protocol
# --------------------------------------------------------------------------------------
def test_import_is_side_effect_free() -> None:
    importlib.import_module("boomber.advanced.recorder")


def test_recorder_satisfies_telemetry_sink(tmp_path) -> None:
    rec = SessionRecorder(tmp_path / "s.jsonl")
    assert isinstance(rec, TelemetrySink)
    rec.close()


# --------------------------------------------------------------------------------------
# core round-trip: record N frames -> replay reproduces detections + timestamps
# --------------------------------------------------------------------------------------
def test_record_then_replay_reproduces_frames(tmp_path) -> None:
    path = tmp_path / "session.jsonl"
    frames = _make_frames(6)

    with SessionRecorder(path) as rec:
        for f in frames:
            rec.publish(f)
        assert rec.count == len(frames)

    replayer = SessionReplayer(path)
    out = replayer.to_list()
    assert len(out) == len(frames)

    for orig, got in zip(frames, out):
        assert got.timestamp == pytest.approx(orig.timestamp)
        assert got.threw == orig.threw
        if orig.detection is None:
            assert got.detection is None
        else:
            assert got.detection is not None
            assert got.detection.u == pytest.approx(orig.detection.u)
            assert got.detection.v == pytest.approx(orig.detection.v)
            assert got.detection.confidence == pytest.approx(orig.detection.confidence)
            assert got.detection.timestamp == pytest.approx(orig.detection.timestamp)
            assert got.detection.class_name == orig.detection.class_name
        if orig.state is None:
            assert got.state is None
        else:
            assert got.state is not None
            np.testing.assert_allclose(got.state.position, orig.state.position)
            np.testing.assert_allclose(got.state.velocity, orig.state.velocity)


def test_jsonl_has_one_json_object_per_frame(tmp_path) -> None:
    path = tmp_path / "session.jsonl"
    frames = _make_frames(5)
    with SessionRecorder(path) as rec:
        for f in frames:
            rec.publish(f)

    lines = path.read_text().splitlines()
    assert len(lines) == len(frames)
    for line in lines:
        obj = json.loads(line)  # each line is valid standalone JSON
        assert "timestamp" in obj


def test_frames_iterator_streams_same_as_to_list(tmp_path) -> None:
    path = tmp_path / "session.jsonl"
    frames = _make_frames(4)
    with SessionRecorder(path) as rec:
        for f in frames:
            rec.publish(f)

    rep = SessionReplayer(path)
    streamed = [f.timestamp for f in rep.frames()]
    listed = [f.timestamp for f in rep.to_list()]
    assert streamed == listed == [f.timestamp for f in frames]


# --------------------------------------------------------------------------------------
# replay adapters: FrameSource + Detector re-emit recorded timestamps/detections
# --------------------------------------------------------------------------------------
def test_as_frame_source_replays_timestamps_then_stops(tmp_path) -> None:
    path = tmp_path / "session.jsonl"
    frames = _make_frames(5)
    with SessionRecorder(path) as rec:
        for f in frames:
            rec.publish(f)

    src = SessionReplayer(path).as_frame_source()
    assert isinstance(src, FrameSource)

    got_ts = []
    while True:
        try:
            ts, img = src.read()
        except StopIteration:
            break
        got_ts.append(ts)
        assert img is None  # no .npz sidecar here -> no images
    assert got_ts == pytest.approx([f.timestamp for f in frames])
    src.close()


def test_as_detector_replays_detections_by_timestamp(tmp_path) -> None:
    path = tmp_path / "session.jsonl"
    frames = _make_frames(6)
    with SessionRecorder(path) as rec:
        for f in frames:
            rec.publish(f)

    rep = SessionReplayer(path)
    det = rep.as_detector()
    assert isinstance(det, Detector)

    for orig in frames:
        got = det.detect(None, orig.timestamp)
        if orig.detection is None:
            assert got is None
        else:
            assert got is not None
            assert got.u == pytest.approx(orig.detection.u)
            assert got.v == pytest.approx(orig.detection.v)
            assert got.timestamp == pytest.approx(orig.detection.timestamp)

    # unknown timestamp -> no detection
    assert det.detect(None, 999.0) is None


def test_replay_drives_core_pipeline_reproducing_detections(tmp_path) -> None:
    # End-to-end: record a *real* synthetic run, then replay it through the live pipeline
    # using only the recorded FrameSource+Detector, and confirm the detections recovered
    # by the replay match the originally recorded ones frame-for-frame.
    from boomber.arm.sim_driver import SimDriver
    from boomber.config import AppConfig
    from boomber.depth import DepthEstimator
    from boomber.pipeline import TargetingPipeline
    from boomber.synthetic import default_demo_scene

    cfg = AppConfig()
    scene = default_demo_scene(cfg.camera, fps=cfg.camera.fps, duration_s=1.0, seed=3)
    depth = DepthEstimator(cfg.camera, R=scene.detector.R, C=scene.detector.C)
    driver = SimDriver(cfg.arm, render=False)
    driver.connect()
    driver.home()

    path = tmp_path / "live.jsonl"
    with SessionRecorder(path) as rec:
        pipe = TargetingPipeline(
            source=scene.source, detector=scene.detector, depth=depth,
            driver=driver, cfg=cfg, on_update=rec.record,
        )
        history = pipe.run()

    n_recorded_dets = sum(1 for r in history if r.detection is not None)
    assert n_recorded_dets >= 5

    # Replay: re-drive a fresh pipeline purely from the recording.
    rep = SessionReplayer(path)
    recorded = rep.to_list()
    assert len(recorded) == len(history)

    driver2 = SimDriver(cfg.arm, render=False)
    driver2.connect()
    driver2.home()
    pipe2 = TargetingPipeline(
        source=rep.as_frame_source(), detector=rep.as_detector(),
        depth=depth, driver=driver2, cfg=cfg,
    )
    replay_history = pipe2.run()

    assert len(replay_history) == len(history)
    # Detections recovered during replay must equal the recorded detections exactly.
    for orig, rr in zip(history, replay_history):
        if orig.detection is None:
            assert rr.detection is None
        else:
            assert rr.detection is not None
            assert rr.detection.u == pytest.approx(orig.detection.u)
            assert rr.detection.v == pytest.approx(orig.detection.v)
            assert rr.timestamp == pytest.approx(orig.timestamp)


# --------------------------------------------------------------------------------------
# PipelineResult adapter
# --------------------------------------------------------------------------------------
def test_record_adapts_pipeline_result(tmp_path) -> None:
    from boomber.pipeline import PipelineResult

    ts = 0.123
    result = PipelineResult(
        timestamp=ts,
        frame=None,
        detection=_detection(ts),
        observation=Observation3D(position=np.array([0.2, 0.0, 0.5]), timestamp=ts),
        state=_state(ts, [0.2, 0.0, 0.5]),
        trajectory=None,
        solution=_solution(),
        threw=True,
    )
    path = tmp_path / "r.jsonl"
    with SessionRecorder(path) as rec:
        rec.record(result)

    out = SessionReplayer(path).to_list()
    assert len(out) == 1
    f = out[0]
    assert f.timestamp == pytest.approx(ts)
    assert f.threw is True
    assert f.detection is not None and f.detection.u == pytest.approx(320.0)
    assert f.solution is not None and f.solution.feasible
    np.testing.assert_allclose(f.state.position, [0.2, 0.0, 0.5])


# --------------------------------------------------------------------------------------
# CSV summary
# --------------------------------------------------------------------------------------
def test_csv_summary_written(tmp_path) -> None:
    path = tmp_path / "session.jsonl"
    frames = _make_frames(6)
    with SessionRecorder(path) as rec:
        for f in frames:
            rec.publish(f)

    csv_path = path.with_suffix(".csv")
    assert csv_path.exists()
    with csv_path.open() as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == len(frames)
    # Header sanity + a few load-bearing fields.
    assert "timestamp" in rows[0]
    assert "feasible" in rows[0]
    # Dropout frames (every 3rd) have no detection flagged.
    assert rows[2]["has_detection"] == "0"
    assert rows[0]["has_detection"] == "1"
    # threw flag is set on exactly one frame (the last non-dropout frame in _make_frames).
    threw_rows = [r for r in rows if r["threw"] == "1"]
    assert len(threw_rows) == 1
    assert rows[0]["threw"] == "0"


# --------------------------------------------------------------------------------------
# optional frame-image sidecar (.npz)
# --------------------------------------------------------------------------------------
def test_save_frames_writes_npz_sidecar_and_replays_images(tmp_path) -> None:
    from boomber.pipeline import PipelineResult

    path = tmp_path / "withimg.jsonl"
    rng = np.random.default_rng(0)
    imgs = [rng.integers(0, 255, size=(4, 4, 3), dtype=np.uint8) for _ in range(3)]

    with SessionRecorder(path, save_frames=True) as rec:
        for i, img in enumerate(imgs):
            rec.record(
                PipelineResult(
                    timestamp=i * 0.03, frame=img, detection=_detection(i * 0.03),
                    observation=None, state=None, trajectory=None, solution=None,
                )
            )

    npz_path = path.with_suffix(".npz")
    assert npz_path.exists()

    src = SessionReplayer(path).as_frame_source()
    recovered = []
    while True:
        try:
            _, img = src.read()
        except StopIteration:
            break
        recovered.append(img)
    assert len(recovered) == len(imgs)
    for orig, got in zip(imgs, recovered):
        np.testing.assert_array_equal(got, orig)


def test_no_save_frames_means_no_npz(tmp_path) -> None:
    path = tmp_path / "noimg.jsonl"
    with SessionRecorder(path, save_frames=False) as rec:
        rec.publish(_make_frames(2)[0])
    assert not path.with_suffix(".npz").exists()


# --------------------------------------------------------------------------------------
# misc behaviour
# --------------------------------------------------------------------------------------
def test_publish_after_close_raises(tmp_path) -> None:
    rec = SessionRecorder(tmp_path / "s.jsonl")
    rec.close()
    with pytest.raises(ValueError):
        rec.publish(_make_frames(1)[0])


def test_close_is_idempotent(tmp_path) -> None:
    rec = SessionRecorder(tmp_path / "s.jsonl")
    rec.publish(_make_frames(1)[0])
    rec.close()
    rec.close()  # second close must not raise


def test_missing_session_file_raises(tmp_path) -> None:
    with pytest.raises(FileNotFoundError):
        SessionReplayer(tmp_path / "does_not_exist.jsonl")


def test_frame_source_infers_fps(tmp_path) -> None:
    path = tmp_path / "fps.jsonl"
    with SessionRecorder(path) as rec:
        for f in _make_frames(10, fps=30.0):
            rec.publish(f)
    src = SessionReplayer(path).as_frame_source()
    assert src.fps == pytest.approx(30.0, rel=1e-3)
