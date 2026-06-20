"""Session recording and offline replay for the Boomber pipeline.

A *session* is the per-frame telemetry of one targeting run, persisted as JSON Lines
(one :class:`~boomber.advanced.contracts.SessionFrame` ``to_dict`` per line). This makes a
run a portable, diffable, append-only artefact that can be:

* **replayed** deterministically offline — :class:`SessionReplayer` re-emits the recorded
  timestamps and detections as a :class:`~boomber.interfaces.FrameSource` /
  :class:`~boomber.interfaces.Detector` pair, so the *exact* recorded perception can be
  pushed back through the live pipeline (depth -> track -> predict -> intercept) without
  any camera, YOLO, or arm; and
* **summarised** — alongside the JSONL the recorder writes a compact CSV (one row per
  frame) for quick spreadsheet/plotting inspection.

:class:`SessionRecorder` satisfies the :class:`~boomber.advanced.contracts.TelemetrySink`
protocol (``publish(SessionFrame)``) and additionally adapts the core
:class:`~boomber.pipeline.PipelineResult` via :meth:`SessionRecorder.record`, so it can be
dropped straight into a pipeline's ``on_update`` hook.

Frame *images* are intentionally kept out of the JSONL (see :class:`SessionFrame`); when
``save_frames=True`` they are buffered and flushed to a sibling ``.npz`` on close.

Dependency-light: stdlib (json/csv/pathlib) + numpy only. No heavy/optional deps, so
``import boomber.advanced.recorder`` always works in the minimal test env.
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Iterator, Optional

import numpy as np

from boomber.advanced.contracts import SessionFrame
from boomber.interfaces import Detector, FrameSource
from boomber.types import Detection

if TYPE_CHECKING:  # avoid importing pipeline at module top (it is import-safe, but lazy is tidy)
    from boomber.pipeline import PipelineResult

__all__ = ["SessionRecorder", "SessionReplayer"]


# Columns of the per-frame CSV summary. Kept flat + numeric where possible for plotting.
_CSV_FIELDS = (
    "timestamp",
    "has_detection",
    "det_u",
    "det_v",
    "det_confidence",
    "pos_x",
    "pos_y",
    "pos_z",
    "speed",
    "feasible",
    "turn_to_deg",
    "elevation_deg",
    "threw",
    "n_tracks",
)


def _summary_row(frame: SessionFrame) -> dict[str, object]:
    """Flatten a :class:`SessionFrame` to one CSV row (missing fields -> empty string)."""
    row: dict[str, object] = {k: "" for k in _CSV_FIELDS}
    row["timestamp"] = float(frame.timestamp)
    row["has_detection"] = int(frame.detection is not None)
    row["threw"] = int(bool(frame.threw))
    row["n_tracks"] = len(frame.tracks)

    if frame.detection is not None:
        d = frame.detection
        row["det_u"] = float(d.u)
        row["det_v"] = float(d.v)
        row["det_confidence"] = float(d.confidence)

    if frame.state is not None:
        p = np.asarray(frame.state.position, float).ravel()
        row["pos_x"], row["pos_y"], row["pos_z"] = (float(p[0]), float(p[1]), float(p[2]))
        row["speed"] = float(frame.state.speed)

    if frame.solution is not None:
        s = frame.solution
        row["feasible"] = int(bool(s.feasible))
        row["turn_to_deg"] = float(s.turn_to_deg)
        row["elevation_deg"] = float(s.elevation_deg)

    return row


def _result_to_session_frame(result: "PipelineResult") -> SessionFrame:
    """Adapt a core :class:`~boomber.pipeline.PipelineResult` to a :class:`SessionFrame`.

    The frame *image* is dropped from the SessionFrame itself (handled separately by the
    recorder's ``.npz`` sidecar); everything else maps one-to-one.
    """
    return SessionFrame(
        timestamp=float(result.timestamp),
        detection=result.detection,
        state=result.state,
        solution=result.solution,
        threw=bool(result.threw),
    )


class SessionRecorder:
    """Append-only writer of :class:`SessionFrame` telemetry (JSONL + CSV summary).

    Satisfies :class:`~boomber.advanced.contracts.TelemetrySink`. Usage::

        with SessionRecorder("run.jsonl") as rec:
            pipe = TargetingPipeline(..., on_update=rec.record)
            pipe.run()

    or directly as a telemetry sink: ``rec.publish(session_frame)``.

    Files written (next to ``path``):

    * ``<path>``            — JSON Lines, one ``SessionFrame.to_dict()`` per line.
    * ``<path stem>.csv``   — flat per-frame summary (see :data:`_CSV_FIELDS`).
    * ``<path stem>.npz``   — *only if* ``save_frames=True``: stacked frame images,
      written on :meth:`close` (keys ``frame_<i>``).

    The JSONL is flushed after every line so a session is durable even if the process is
    killed mid-run.
    """

    def __init__(self, path: str | Path, save_frames: bool = False) -> None:
        self.path = Path(path)
        self.save_frames = bool(save_frames)
        self.path.parent.mkdir(parents=True, exist_ok=True)

        self.csv_path = self.path.with_suffix(".csv")
        self.frames_path = self.path.with_suffix(".npz")

        self._jsonl = self.path.open("w", encoding="utf-8")
        self._csv_file = self.csv_path.open("w", encoding="utf-8", newline="")
        self._csv = csv.DictWriter(self._csv_file, fieldnames=list(_CSV_FIELDS))
        self._csv.writeheader()

        self._images: list[np.ndarray] = []  # buffered frame images (save_frames only)
        self._count = 0
        self._closed = False

    # -- TelemetrySink ----------------------------------------------------------------
    def publish(self, frame: SessionFrame) -> None:
        """Append ``frame`` to the JSONL and its summary row to the CSV."""
        if self._closed:
            raise ValueError("recorder is closed")
        self._jsonl.write(json.dumps(frame.to_dict()))
        self._jsonl.write("\n")
        self._jsonl.flush()
        self._csv.writerow(_summary_row(frame))
        self._csv_file.flush()
        self._count += 1

    # -- pipeline adapter --------------------------------------------------------------
    def record(self, result: "PipelineResult") -> None:
        """Adapt a core :class:`~boomber.pipeline.PipelineResult` and publish it.

        Designed to be passed directly as the pipeline's ``on_update`` callback. When
        ``save_frames`` is set, the result's image (if any) is buffered for the ``.npz``.
        """
        if self.save_frames and getattr(result, "frame", None) is not None:
            self._images.append(np.asarray(result.frame))
        self.publish(_result_to_session_frame(result))

    @property
    def count(self) -> int:
        """Number of frames written so far."""
        return self._count

    def close(self) -> None:
        """Flush and close all files; flush buffered images to the ``.npz`` sidecar."""
        if self._closed:
            return
        self._closed = True
        try:
            self._jsonl.close()
            self._csv_file.close()
        finally:
            if self.save_frames and self._images:
                np.savez_compressed(
                    self.frames_path,
                    **{f"frame_{i}": img for i, img in enumerate(self._images)},
                )

    def __enter__(self) -> "SessionRecorder":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


# --------------------------------------------------------------------------------------
# Replay
# --------------------------------------------------------------------------------------
class _ReplayFrameSource:
    """A :class:`~boomber.interfaces.FrameSource` that re-emits recorded timestamps.

    Walks the recorded frames in order, returning ``(timestamp, image_or_None)`` and
    raising :class:`StopIteration` once exhausted — matching the synthetic source
    contract so it drops into the existing pipeline unchanged. ``fps`` is inferred from
    the median inter-frame spacing (defaults to 30 if undeterminable).
    """

    def __init__(self, frames: list[SessionFrame], images: list[Optional[np.ndarray]] | None = None):
        self._frames = frames
        self._images = images
        self._i = 0
        self.fps = _infer_fps([f.timestamp for f in frames])

    def read(self) -> tuple[float, Optional[np.ndarray]]:
        if self._i >= len(self._frames):
            raise StopIteration
        ts = float(self._frames[self._i].timestamp)
        img = None
        if self._images is not None and self._i < len(self._images):
            img = self._images[self._i]
        self._i += 1
        return ts, img

    def close(self) -> None:  # nothing to release
        pass


class _ReplayDetector:
    """A :class:`~boomber.interfaces.Detector` that replays recorded detections.

    Indexed by timestamp: ``detect(frame, timestamp)`` returns the recorded
    :class:`~boomber.types.Detection` for that exact timestamp (or ``None`` if the
    recorded frame had no detection / the timestamp is unknown). Pairing this with
    :class:`_ReplayFrameSource` reproduces the original perception stream exactly.
    """

    def __init__(self, frames: list[SessionFrame]):
        # Map timestamp -> Detection (or None). Keyed on the float ts the source emits.
        self._by_ts: dict[float, Optional[Detection]] = {
            float(f.timestamp): f.detection for f in frames
        }

    def detect(self, frame: Optional[np.ndarray], timestamp: float) -> Optional[Detection]:
        return self._by_ts.get(float(timestamp))


def _infer_fps(timestamps: list[float]) -> float:
    """Estimate fps from recorded timestamps via the median spacing (fallback 30.0)."""
    if len(timestamps) < 2:
        return 30.0
    diffs = np.diff(np.asarray(timestamps, float))
    diffs = diffs[diffs > 1e-9]
    if diffs.size == 0:
        return 30.0
    return float(1.0 / np.median(diffs))


class SessionReplayer:
    """Reads a recorded session (JSONL) back into :class:`SessionFrame` objects.

    Provides offline-replay adapters that re-emit the recorded perception so a captured
    run can be re-driven through the *live* pipeline deterministically::

        rep = SessionReplayer("run.jsonl")
        pipe = TargetingPipeline(
            source=rep.as_frame_source(),
            detector=rep.as_detector(),
            depth=..., driver=..., cfg=...,
        )
        pipe.run()

    If a sibling ``.npz`` of frame images exists (written by a ``save_frames`` recorder),
    it is loaded so the frame source also re-emits the original images.
    """

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        if not self.path.exists():
            raise FileNotFoundError(self.path)

    def frames(self) -> Iterator[SessionFrame]:
        """Yield each recorded :class:`SessionFrame` in file order (streaming)."""
        with self.path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                yield SessionFrame.from_dict(json.loads(line))

    def to_list(self) -> list[SessionFrame]:
        """Eagerly read the whole session into a list of :class:`SessionFrame`."""
        return list(self.frames())

    def _load_images(self) -> Optional[list[Optional[np.ndarray]]]:
        """Load the sibling ``.npz`` frame images if present, else ``None``."""
        npz_path = self.path.with_suffix(".npz")
        if not npz_path.exists():
            return None
        with np.load(npz_path) as data:
            keys = sorted(data.files, key=lambda k: int(k.rsplit("_", 1)[-1]))
            return [data[k] for k in keys]

    def as_frame_source(self) -> FrameSource:
        """Return a :class:`~boomber.interfaces.FrameSource` over the recorded timestamps."""
        frames = self.to_list()
        return _ReplayFrameSource(frames, images=self._load_images())

    def as_detector(self) -> Detector:
        """Return a :class:`~boomber.interfaces.Detector` replaying recorded detections by ts."""
        return _ReplayDetector(self.to_list())
